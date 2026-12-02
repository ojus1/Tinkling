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
"$ZIG_BIN" build ar-bins -Doptimize=ReleaseFast
echo "TIMING end build $(now_ms)"

# Acquire exclusive RX 7900 XTX lock ONLY for GPU benchmark execution (prevents multi-lane VRAM OOM)
exec 9>"$GPU_LOCK"
echo "TIMING start gpu_lock_wait $(now_ms)"
flock -x 9
echo "TIMING end gpu_lock_wait $(now_ms)"

# 2. Fast 12K (or 64K) full-architecture training kernel benchmark
echo "TIMING start bench_train $(now_ms)"
TRAIN_ARGS=(--seq-len "$SEQ_LEN" --trials "$TRIALS")
if [[ "$TRIALS" -eq 1 ]]; then TRAIN_ARGS+=(--quick); fi
TRAIN_OUT="$(./zig-out/bin/bench-train-ar "${TRAIN_ARGS[@]}" 2>&1)" || { echo "$TRAIN_OUT" >&2; exit 1; }
echo "TIMING end bench_train $(now_ms)"

# 3. Decode benchmark (AR_SYNTHETIC=1 fast ~2s synthetic + full 64K decode attn; AR_SYNTHETIC=0 real checkpoint)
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

# Release GPU lock immediately before Python parsing
flock -u 9
exec 9>&-

# 4. Parse JSON outputs, enforce hard VRAM/sanity guards, compute roofline + METRIC lines
TRAIN_OUT="$TRAIN_OUT" DEC_OUT="$DEC_OUT" python3 - <<'PY'
import json, os, sys

def parse(text, prefix):
    for line in reversed(text.splitlines()):
        idx = line.find(prefix)
        if idx != -1:
            return json.loads(line[idx + len(prefix):].strip())
    raise RuntimeError(f"Missing {prefix} in output:\n{text[-800:]}")

t = parse(os.environ["TRAIN_OUT"], "JUDGE_64K_JSON:")
d = parse(os.environ["DEC_OUT"], "JUDGE_DECODE_JSON:")

if not t.get("pass") or not d.get("pass"):
    print(f"BENCH GUARD FAILED: train_pass={t.get('pass')} decode_pass={d.get('pass')}", file=sys.stderr)
    sys.exit(1)

peak_vram = max(float(t["peak_vram_gib"]), float(d["peak_vram_gib"]))
if peak_vram >= 22.5:
    print(f"VRAM GUARD FAILED: peak_vram_gib={peak_vram:.3f} >= 22.5", file=sys.stderr)
    sys.exit(1)

max_sane_decode = 2000.0 if d["mode"] == "real_checkpoint" else 50000.0
if float(d["decode_base_tok_per_s"]) > max_sane_decode or float(d["decode_base_ms_per_tok"]) < 0.02:
    print(f"TIMING SANITY GUARD FAILED: bogus decode_tok_s={d['decode_base_tok_per_s']} (likely first-call prefill stall inflating pf_ms)", file=sys.stderr)
    sys.exit(1)

# Round-8 Baseline anchors (RX 7900 XTX joint E2E RL/SFT + Unit baseline -> combined_score = 100.0)
BASE_E2E_MS = 4460.0 if d["mode"] == "real_checkpoint" else 220.0
BASE_TRAIN_TOK_S = 1823.0
BASE_DECODE_TOK_S = 81.00 if d["mode"] == "real_checkpoint" else 2110.0
BASE_DK_48PASS_MS = 3.12

e2e_rl_ms = max(float(d.get("e2e_rl_step_ms", BASE_E2E_MS)), 1.0)
r_e2e = max(BASE_E2E_MS / e2e_rl_ms, 1e-6)
r_train = max(float(t["p3_tok_per_s"]) / BASE_TRAIN_TOK_S, 1e-6)
r_decode = max(float(d["decode_base_tok_per_s"]) / BASE_DECODE_TOK_S, 1e-6)
r_dk = max(BASE_DK_48PASS_MS / max(float(d["dk_proj_48pass_ms"]), 1e-6), 1e-6)

# Geometric-mean composite score (higher is better; 100.0 = Round-8 baseline)
# Balances real E2E GRPO+SFT RL step (35%), 12K training kernels (30%), single-stream real decode (25%), and 64K DecAttn (10%).
combined_score = 100.0 * (r_e2e ** 0.35) * (r_train ** 0.30) * (r_decode ** 0.25) * (r_dk ** 0.10)

# RX 7900 XTX Roofline Diagnostics (960 GB/s GDDR6, ~122 TFLOP/s BF16 WMMA)
# Exact active weights read per T=1 token across 48 visits on TML-d24-varloop-research:
# 2.58 GB dense attn + 0.11 GB controllers + 1.76 GB active 8/128 experts + 0.93 GB LM head = 5.38 GB
est_active_bytes_per_tok_gb = 5.38 if d["mode"] == "real_checkpoint" else 1.66
decode_eff_gbps = est_active_bytes_per_tok_gb / max(float(d["decode_base_ms_per_tok"]) / 1000.0, 1e-6)
roofline_decode_bw_pct = min(100.0, 100.0 * decode_eff_gbps / 960.0)
roofline_moe_tflops_pct = 100.0 * float(t["moe_fwd_tflops"]) / 122.0
roofline_glob_tflops_pct = 100.0 * float(t["global_fwd_tflops"]) / 122.0

# Human-readable bottleneck summary for the agent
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
print(f"  Decode eff. BW: {decode_eff_gbps:.1f} GB/s ({roofline_decode_bw_pct:.1f}% of 960 GB/s) | 64K Decode Attn 48-pass: {d['dk_proj_48pass_ms']:.2f} ms (Global64K={d['dk_glob_64k_us']:.0f} us)")
print(f"  Compute TFLOP/s: MoE={t['moe_fwd_tflops']:.1f} ({roofline_moe_tflops_pct:.1f}% of 122) | GlobalFA2={t['global_fwd_tflops']:.1f} ({roofline_glob_tflops_pct:.1f}%)")
print(f"  Train P=3 ({p3_s:.2f}s, {t['p3_tok_per_s']:.1f} tok/s) top breakdown:")
for name, sec in sorted(parts, key=lambda x: -x[1]):
    print(f"    - {name:25s}: {sec:6.2f}s ({100.0*sec/max(p3_s,1e-6):4.1f}%)")
print(f"  Real ckpt: load={d['ckpt_load_ms']:.0f}ms | prefill={d['prefill_tok_per_s']:.1f} tok/s | decode={d['decode_base_tok_per_s']:.2f} tok/s | ELM fwdbwd={d['fwdbwd_ms']:.1f}ms (loss {d['loss_start']:.3f}->{d['loss_end']:.3f})")
print(f"  E2E RL Step: {e2e_rl_ms:.1f}ms (GRPO G=4={d.get('e2e_grpo_ms', 0):.1f}ms | FwdOnly={d.get('e2e_fwd_only_ms', 0):.1f}ms | ELM FwdBwd={d['fwdbwd_ms']:.1f}ms) | Canary Paris lp={d.get('canary_paris_lp', 0):.3f}, T=1-vs-PF max_diff={d.get('decode_prefill_max_diff', 0):.4f}")
print(f"  Resources: peak_vram={peak_vram:.3f} GiB (<22.5) | arena_hwm={t['arena_hwm_mib']:.1f} MiB | pcie_overlap={t['pcie_overlap_ratio']*100:.1f}%")

# Structured METRIC lines parsed by pi-autoresearch
metrics = [
    ("combined_score", round(combined_score, 4)),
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
    ("pcie_overlap_pct", round(float(t["pcie_overlap_ratio"]) * 100.0, 2)),
    ("roofline_decode_bw_pct", round(roofline_decode_bw_pct, 2)),
    ("roofline_moe_pct", round(roofline_moe_tflops_pct, 2)),
]
for k, v in metrics:
    print(f"METRIC {k}={v}")
PY
