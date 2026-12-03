#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

ZIG_BIN="${ZIG_BIN:-$(command -v zig || echo "$HOME/.local/bin/zig")}"
SEQ_LEN="${AR_SEQ_LEN:-12288}"
TRIALS="${AR_TRIALS:-1}"
AR_SYNTHETIC="${AR_SYNTHETIC:-1}"
GPU_LOCK="${AR_GPU_LOCK:-/tmp/inkling-tinker-gpu.lock}"
DEFAULT_MODEL_DIR="$HOME/.cache/huggingface/hub/models--thinkingmachines--TML-d24-varloop-research/snapshots/422ff4f8301c1e26ffbc3ec999a16f4bb450e78c"
MODEL_DIR="${INKLING_MODEL_DIR:-$DEFAULT_MODEL_DIR}"

now_ms() { date +%s%3N; }

# 1. Build ReleaseFast binaries (CPU-only: runs in parallel across swarm lanes!)
echo "TIMING start build $(now_ms)"
"$ZIG_BIN" build -Doptimize=ReleaseFast
"$ZIG_BIN" build ar-bins -Doptimize=ReleaseFast
echo "TIMING end build $(now_ms)"

# Acquire exclusive RX 7900 XTX lock ONLY for GPU benchmark execution (prevents multi-lane VRAM OOM)
exec 9>"$GPU_LOCK"
echo "TIMING start gpu_lock_wait $(now_ms)"
flock -x 9
echo "TIMING end gpu_lock_wait $(now_ms)"

SRV_PID=""
SPILL_DIR="/tmp/inkling_ar_spill_$$"
cleanup_srv() {
  if [[ -n "$SRV_PID" ]]; then
    kill "$SRV_PID" 2>/dev/null || true
    wait "$SRV_PID" 2>/dev/null || true
    SRV_PID=""
  fi
  rm -rf "$SPILL_DIR" 2>/dev/null || true
  flock -u 9 2>/dev/null || true
}
trap cleanup_srv EXIT

# 2. Fast 12K (or 64K) full-architecture training kernel benchmark
echo "TIMING start bench_train $(now_ms)"
TRAIN_ARGS=(--seq-len "$SEQ_LEN" --trials "$TRIALS")
if [[ "$TRIALS" -eq 1 ]]; then TRAIN_ARGS+=(--quick); fi
TRAIN_OUT="$(./zig-out/bin/bench-train-ar "${TRAIN_ARGS[@]}" 2>&1)" || { echo "$TRAIN_OUT" >&2; exit 1; }
echo "TIMING end bench_train $(now_ms)"

# 3. Decode + DSpark + E2E GRPO RL benchmark
echo "TIMING start bench_decode $(now_ms)"
if [[ "$AR_SYNTHETIC" != "1" && -d "$MODEL_DIR" ]]; then
  DEC_TRIALS="${AR_DECODE_TRIALS:-3}"
  DEC_ARGS=(--trials "$DEC_TRIALS" --prompt-len 128 --gen-tokens 32 --train-steps 2 --model-dir "$MODEL_DIR")
else
  DEC_ARGS=(--trials "$TRIALS" --prompt-len 64 --gen-tokens 32 --train-steps 2)
  if [[ "$TRIALS" -eq 1 ]]; then DEC_ARGS+=(--quick); fi
fi
DEC_OUT="$(./zig-out/bin/bench-decode-ar "${DEC_ARGS[@]}" 2>&1)" || { echo "$DEC_OUT" >&2; exit 1; }
echo "TIMING end bench_decode $(now_ms)"

# 4. Live OpenAI (/v1/chat/completions) + Anthropic (/v1/messages) Streaming HTTP TTFT & TPS + DSpark benchmark
HTTP_OUT=""
if [[ "$AR_SYNTHETIC" != "1" && -d "$MODEL_DIR" ]]; then
  echo "TIMING start bench_http $(now_ms)"
  PORT="$(python3 -c 'import socket; s=socket.socket(); s.bind(("127.0.0.1",0)); print(s.getsockname()[1]); s.close()')"
  mkdir -p "$SPILL_DIR"
  ./zig-out/bin/inkling-tinker-server --host 127.0.0.1 --port "$PORT" --model-dir "$MODEL_DIR" --spill-dir "$SPILL_DIR" >"/tmp/inkling_ar_srv_${PORT}.log" 2>&1 &
  SRV_PID=$!
  HTTP_OUT="$(python3 tests/test_agentic_evals.py --url "http://127.0.0.1:${PORT}" --bench-http 2>&1)" || {
    echo "$HTTP_OUT" >&2
    tail -n 30 "/tmp/inkling_ar_srv_${PORT}.log" >&2 || true
    exit 1
  }
  kill "$SRV_PID" 2>/dev/null || true
  wait "$SRV_PID" 2>/dev/null || true
  SRV_PID=""
  rm -f "/tmp/inkling_ar_srv_${PORT}.log"
  rm -rf "$SPILL_DIR"
  echo "TIMING end bench_http $(now_ms)"
fi

# Release GPU lock immediately before Python parsing
flock -u 9
exec 9>&-

# 5. Parse JSON outputs, enforce hard VRAM/sanity/agentic guards, compute roofline + METRIC lines
TRAIN_OUT="$TRAIN_OUT" DEC_OUT="$DEC_OUT" HTTP_OUT="$HTTP_OUT" python3 - <<'PY'
import json, os, sys

def parse(text, prefix):
    for line in reversed(text.splitlines()):
        idx = line.find(prefix)
        if idx != -1:
            return json.loads(line[idx + len(prefix):].strip())
    raise RuntimeError(f"Missing {prefix} in output:\n{text[-800:]}")

t = parse(os.environ["TRAIN_OUT"], "JUDGE_64K_JSON:")
d = parse(os.environ["DEC_OUT"], "JUDGE_DECODE_JSON:")
http_raw = os.environ.get("HTTP_OUT", "").strip()
h = parse(http_raw, "AGENTIC_HTTP_JSON:") if http_raw else None

if not t.get("pass") or not d.get("pass"):
    print(f"BENCH GUARD FAILED: train_pass={t.get('pass')} decode_pass={d.get('pass')}", file=sys.stderr)
    sys.exit(1)

if not d.get("dspark_parity_ok", True):
    print("DSPARK PARITY GUARD FAILED: dspark_parity_ok=false", file=sys.stderr)
    sys.exit(1)

if d["mode"] == "real_checkpoint" and float(d.get("dspark_avg_tok_per_step", 0.0)) < 2.0:
    print(f"DSPARK ACCEPTANCE GUARD FAILED: avg_tok_per_step={d.get('dspark_avg_tok_per_step')} < 2.0", file=sys.stderr)
    sys.exit(1)

peak_vram = max(float(t["peak_vram_gib"]), float(d["peak_vram_gib"]))
if peak_vram >= 22.5:
    print(f"VRAM GUARD FAILED: peak_vram_gib={peak_vram:.3f} >= 22.5", file=sys.stderr)
    sys.exit(1)

max_sane_decode = 2000.0 if d["mode"] == "real_checkpoint" else 50000.0
if float(d["decode_base_tok_per_s"]) > max_sane_decode or float(d["decode_base_ms_per_tok"]) < 0.02:
    print(f"TIMING SANITY GUARD FAILED: bogus decode_tok_s={d['decode_base_tok_per_s']}", file=sys.stderr)
    sys.exit(1)

if h is not None:
    if not h.get("pass"):
        print(f"AGENTIC HTTP GUARD FAILED: {h}", file=sys.stderr)
        sys.exit(1)
    if int(h.get("cached_tokens_total", 0)) < 400:
        print(f"PREFIX CACHE GUARD FAILED: cached_tokens_total={h.get('cached_tokens_total')} < 400", file=sys.stderr)
        sys.exit(1)
    if int(h.get("aime_tokens", 0)) < 100:
        print(f"AIME TOKEN GUARD FAILED: aime_tokens={h.get('aime_tokens')} < 100", file=sys.stderr)
        sys.exit(1)

# Round-9 Baseline anchors (RX 7900 XTX joint HTTP TTFT/TPS + DSpark + E2E GRPO + 12K Train -> combined_score = 100.0)
BASE_E2E_MS = 1935.0 if d["mode"] == "real_checkpoint" else 136.0
BASE_TRAIN_TOK_S = 1845.0
BASE_DECODE_TOK_S = 80.50 if d["mode"] == "real_checkpoint" else 1310.0
BASE_DSPARK_TOK_S = 44.76 if d["mode"] == "real_checkpoint" else 1310.0
BASE_DK_48PASS_MS = 3.12
BASE_AGENTIC_TPS = 69.60
BASE_AIME_TPS = 51.00
BASE_COLD_TTFT_MS = 389.0
BASE_CACHED_TTFT_MS = 283.0

e2e_rl_ms = max(float(d.get("e2e_rl_step_ms", BASE_E2E_MS)), 1.0)
dspark_tok_s = max(float(d.get("dspark_tok_per_s", d["decode_base_tok_per_s"])), 1e-3)
r_e2e = max(BASE_E2E_MS / e2e_rl_ms, 1e-6)
r_train = max(float(t["p3_tok_per_s"]) / BASE_TRAIN_TOK_S, 1e-6)
r_decode = max(float(d["decode_base_tok_per_s"]) / BASE_DECODE_TOK_S, 1e-6)
r_dspark = max(dspark_tok_s / BASE_DSPARK_TOK_S, 1e-6)
r_dk = max(BASE_DK_48PASS_MS / max(float(d["dk_proj_48pass_ms"]), 1e-6), 1e-6)

if h is not None:
    agentic_tps = max(float(h["agentic_tps"]), 1e-3)
    aime_tps = max(float(h["aime_tps"]), 1e-3)
    cold_ttft_ms = max(float(h["agentic_cold_ttft_ms"]), 1.0)
    cached_ttft_ms = max(float(h["agentic_cached_ttft_ms"]), 1.0)
    aime_ttft_ms = max(float(h["aime_ttft_ms"]), 1.0)
    cached_tokens_total = int(h["cached_tokens_total"])
    r_http_tps = ((agentic_tps / BASE_AGENTIC_TPS) * (aime_tps / BASE_AIME_TPS)) ** 0.5
    r_http_ttft = ((BASE_COLD_TTFT_MS / cold_ttft_ms) * (BASE_CACHED_TTFT_MS / cached_ttft_ms)) ** 0.5
    # Geometric-mean composite score (100.0 = Round-9 baseline):
    #   20% live OpenAI/Anthropic HTTP TPS (agentic + AIME25 via DSpark)
    #   15% raw DSpark tok/s (lossless parity-checked)
    #   10% live OpenAI/Anthropic HTTP TTFT (cold + multi-turn cached)
    #   25% E2E GRPO+SFT RL step
    #   20% 12K P=3 training kernels
    #    5% non-speculative T=1 decode
    #    5% 64K DecAttn
    combined_score = (
        100.0
        * (r_http_tps ** 0.20)
        * (r_dspark ** 0.15)
        * (r_http_ttft ** 0.10)
        * (r_e2e ** 0.25)
        * (r_train ** 0.20)
        * (r_decode ** 0.05)
        * (r_dk ** 0.05)
    )
else:
    agentic_tps = 0.0
    aime_tps = 0.0
    cold_ttft_ms = 0.0
    cached_ttft_ms = 0.0
    aime_ttft_ms = 0.0
    cached_tokens_total = 0
    combined_score = 100.0 * (r_e2e ** 0.35) * (r_train ** 0.30) * (r_decode ** 0.25) * (r_dk ** 0.10)

est_active_bytes_per_tok_gb = 5.38 if d["mode"] == "real_checkpoint" else 1.66
decode_eff_gbps = est_active_bytes_per_tok_gb / max(float(d["decode_base_ms_per_tok"]) / 1000.0, 1e-6)
roofline_decode_bw_pct = min(100.0, 100.0 * decode_eff_gbps / 960.0)
roofline_moe_tflops_pct = 100.0 * float(t["moe_fwd_tflops"]) / 122.0
roofline_glob_tflops_pct = 100.0 * float(t["global_fwd_tflops"]) / 122.0

p3_s = float(t["p3_step_s"])
parts = [
    ("48x Attn Linear+Ops", 48.0 * float(t["attn_ops_ms"]) / 1000.0),
    ("48x MoE-128 Chunk-16", (44.0 * (float(t["moe_nvfp4_fwd_ms"]) + float(t["moe_nvfp4_bwd_ms"])) + 4.0 * (float(t["moe_mxfp8_fwd_ms"]) + float(t["moe_mxfp8_bwd_ms"]))) / 1000.0),
    ("96x Rank-64 MessageGate", 96.0 * float(t["message_gate_ms"]) / 1000.0),
    ("40x SWA-1024 FA2", 40.0 * (float(t["swa_fwd_ms"]) + float(t["swa_bwd_ms"])) / 1000.0),
    ("8x Global FA2", 8.0 * (float(t["global_fwd_ms"]) + float(t["global_bwd_ms"])) / 1000.0),
    ("Chunked CE-30", float(t["ce_64k_ms"]) / 1000.0),
]
print(f"=== Roofline & Bottleneck Diagnostics (T={t['seq_len']}, decode={d['mode']}) ===")
print(f"  Decode eff. BW: {decode_eff_gbps:.1f} GB/s ({roofline_decode_bw_pct:.1f}% of 960 GB/s) | T=1={d['decode_base_tok_per_s']:.2f} tok/s | DSpark={dspark_tok_s:.2f} tok/s (avg_tok/step={d.get('dspark_avg_tok_per_step', 0):.2f})")
if h is not None:
    print(f"  Live OpenAI+Anthropic HTTP: cold_TTFT={cold_ttft_ms:.1f}ms | cached_TTFT={cached_ttft_ms:.1f}ms (hits={cached_tokens_total}) | agentic_TPS={agentic_tps:.2f} | AIME25_TPS={aime_tps:.2f} (TTFT={aime_ttft_ms:.1f}ms)")
print(f"  Compute TFLOP/s: MoE={t['moe_fwd_tflops']:.1f} ({roofline_moe_tflops_pct:.1f}% of 122) | GlobalFA2={t['global_fwd_tflops']:.1f} ({roofline_glob_tflops_pct:.1f}%)")
print(f"  Train P=3 ({p3_s:.2f}s, {t['p3_tok_per_s']:.1f} tok/s) top breakdown:")
for name, sec in sorted(parts, key=lambda x: -x[1]):
    print(f"    - {name:25s}: {sec:6.2f}s ({100.0*sec/max(p3_s,1e-6):4.1f}%)")
print(f"  E2E RL Step: {e2e_rl_ms:.1f}ms (GRPO G=4={d.get('e2e_grpo_ms', 0):.1f}ms | FwdOnly={d.get('e2e_fwd_only_ms', 0):.1f}ms | ELM FwdBwd={d['fwdbwd_ms']:.1f}ms) | Canary Paris lp={d.get('canary_paris_lp', 0):.3f}, T=1-vs-PF={d.get('decode_prefill_max_diff', 0):.4f}")
print(f"  Resources: peak_vram={peak_vram:.3f} GiB (<22.5) | arena_hwm={t['arena_hwm_mib']:.1f} MiB")

metrics = [
    ("combined_score", round(combined_score, 4)),
    ("dspark_tok_s", round(dspark_tok_s, 3)),
    ("dspark_avg_tok", round(float(d.get("dspark_avg_tok_per_step", 0.0)), 2)),
    ("agentic_tps", round(agentic_tps, 2)),
    ("aime_tps", round(aime_tps, 2)),
    ("agentic_cold_ttft_ms", round(cold_ttft_ms, 2)),
    ("agentic_cached_ttft_ms", round(cached_ttft_ms, 2)),
    ("aime_ttft_ms", round(aime_ttft_ms, 2)),
    ("cached_tokens_total", cached_tokens_total),
    ("e2e_rl_step_ms", round(e2e_rl_ms, 2)),
    ("e2e_grpo_ms", round(float(d.get("e2e_grpo_ms", 0.0)), 2)),
    ("e2e_fwd_only_ms", round(float(d.get("e2e_fwd_only_ms", 0.0)), 2)),
    ("decode_tok_s", round(float(d["decode_base_tok_per_s"]), 3)),
    ("decode_ms_tok", round(float(d["decode_base_ms_per_tok"]), 3)),
    ("prefill_tok_s", round(float(d["prefill_tok_per_s"]), 2)),
    ("dk_64k_48pass_ms", round(float(d["dk_proj_48pass_ms"]), 3)),
    ("train_p3_tok_s", round(float(t["p3_tok_per_s"]), 2)),
    ("train_p3_step_s", round(p3_s, 4)),
    ("train_p1_step_s", round(float(t["p1_step_s"]), 4)),
    ("attn_ops_ms", round(float(t["attn_ops_ms"]), 3)),
    ("moe_nvfp4_ms", round(float(t["moe_nvfp4_fwd_ms"]) + float(t["moe_nvfp4_bwd_ms"]), 3)),
    ("message_gate_ms", round(float(t["message_gate_ms"]), 3)),
    ("swa_fa2_ms", round(float(t["swa_fwd_ms"]) + float(t["swa_bwd_ms"]), 3)),
    ("global_fa2_ms", round(float(t["global_fwd_ms"]) + float(t["global_bwd_ms"]), 3)),
    ("ce_ms", round(float(t["ce_64k_ms"]), 3)),
    ("real_fwdbwd_ms", round(float(d["fwdbwd_ms"]), 2)),
    ("ckpt_load_ms", round(float(d["ckpt_load_ms"]), 1)),
    ("peak_vram_gib", round(peak_vram, 4)),
    ("arena_hwm_mib", round(float(t["arena_hwm_mib"]), 1)),
    ("roofline_decode_bw_pct", round(roofline_decode_bw_pct, 2)),
    ("roofline_moe_pct", round(roofline_moe_tflops_pct, 2)),
]
for k, v in metrics:
    print(f"METRIC {k}={v}")
PY
