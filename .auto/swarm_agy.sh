#!/usr/bin/env bash
# Parallel Multi-Lane `agy` Auto-Research Swarm (Isolated Git Worktrees + Serialized GPU Lock)
#
# Architecture:
#   - Spawns 3 parallel `agy` optimization lanes in isolated git worktrees (`.auto/worktrees/<lane>`),
#     each owning DISJOINT files so edits never conflict:
#       1. `flash-attn` : kernels/flash_attn_inkling.hip, src/kernels/attn.zig
#       2. `loop-ce`    : kernels/loop_res.hip, kernels/loss_optim.hip, src/kernels/moe_loss.zig
#       3. `moe-decode` : kernels/moe_quant.hip, kernels/attn_ops.hip, src/model/inkling2.zig
#   - Lanes reason, edit, and compile Zig/HIP IN PARALLEL on the 12-thread CPU.
#   - `.auto/measure.sh` and `.auto/checks.sh` automatically serialize GPU execution via
#     `flock /tmp/inkling-tinker-gpu.lock` so lanes NEVER OOM the RX 7900 XTX.
#   - Defaults to `AR_SYNTHETIC=1` + `AR_SEQ_LEN=12288` (~6s GPU hold per eval!) so 3 lanes
#     barely wait on the GPU lock.
#
# Usage:
#   ./.auto/swarm_agy.sh start                   # launch 3 parallel lanes (10 iters each)
#   ITERS=20 AGY_EFFORT=high ./.auto/swarm_agy.sh start
#   ./.auto/swarm_agy.sh status                  # show all lane leaderboards + live PIDs
#   ./.auto/swarm_agy.sh stop                    # gracefully stop all lane workers
#   ./.auto/swarm_agy.sh merge                   # merge winning lane commits into current branch & verify
#   ./.auto/swarm_agy.sh clean                   # remove worktrees & swarm branches

set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

AGY_BIN="${AGY_BIN:-$(command -v agy || echo "$HOME/.local/bin/agy")}"
ITERS="${ITERS:-10}"
AGY_EFFORT="${AGY_EFFORT:-}"
AGY_TIMEOUT="${AGY_TIMEOUT:-22m}"
AGY_MODEL="${AGY_MODEL:-}"
AGY_PERMS="${AGY_PERMS:---dangerously-skip-permissions}"
AR_SYNTHETIC="${AR_SYNTHETIC:-1}"
AR_SEQ_LEN="${AR_SEQ_LEN:-12288}"

SWARM_DIR="$ROOT/.auto/swarm"
WT_ROOT="$SWARM_DIR/worktrees"
PID_DIR="$SWARM_DIR/pids"
LOG_DIR="$SWARM_DIR/logs"

LANES=("dspark-http-r15" "verify-grpo-r15" "train-fa2-r15")

lane_files() {
  case "$1" in
    dspark-http-r15) echo "kernels/dspark.hip src/model/dspark.zig src/model/prefix_kv_cache.zig src/server/chat_api.zig src/server/tokenizer.zig src/server/http.zig" ;;
    verify-grpo-r15) echo "kernels/attn_ops.hip src/model/inkling2.zig src/model/kv_cache.zig src/rocm/hip.zig src/main.zig" ;;
    train-fa2-r15)   echo "kernels/flash_attn_inkling.hip src/kernels/attn.zig kernels/loop_res.hip kernels/moe_quant.hip kernels/loss_optim.hip src/kernels/moe_loss.zig src/rocm/hipblaslt.zig" ;;
  esac
}

lane_eval_mode() {
  case "$1" in
    dspark-http-r15) echo "real" ;;
    verify-grpo-r15) echo "real" ;;
    train-fa2-r15)   echo "real" ;;
  esac
}

lane_focus() {
  case "$1" in
    dspark-http-r15)
      echo "FINAL ROUND 15 — PUSH LIVE HTTP TPS > 115, CACHED TTFT < 100ms, DSPARK > 115 TOK/S! (Round 14 hit combined_score=171.70: DSpark=109.55, agentic_TPS=106.45, AIME25_TPS=107.93 [TTFT=119.6ms], cold_TTFT=187.0ms, cached_TTFT=110.2ms w/ 709 hits, Peak VRAM=20.356 GiB!). DEAD ENDS TO AVOID: Do NOT quantize draft lm_head to W4A16/INT4 (proven twice to drop avg_tok/step 2.58->2.38!) and do NOT raise verify_gamma=4 (proven slower on 128-expert MoE!). HIGH-PROBABILITY WINS: (1) Multi-turn PrefixKvCache + HTTP hot path: snapshot tiny 3-layer dspark_kv alongside PrefixKvCache (~12 MiB) so Turn 2 & Turn 3 restore full DSpark KV immediately; remove redundant hipStreamSynchronize / host copies in prefix_kv_cache.zig, chat_api.zig, tokenizer.zig, http.zig! (2) Cut host/graph overhead in dspark.zig (fuse commitTargetTaps + proposeBlock or overlap D2H/H2D syncs) while keeping W8A16 exact so avg_tok/step stays >= 2.58! (3) Pipeline SSE token emission & BPE decoding. MUST keep dspark_parity_ok=true, cached_tokens_total>=400, Peak VRAM < 22.5 GiB!"
      ;;
    verify-grpo-r15)
      echo "FINAL ROUND 15 — SHIP T>=20 WMMA CACHED TTFT (<102ms) + FASTER B=4 LM_HEAD/ATTN_IN/WO & ELM FWDBWD (<300ms)! (Round 14 hit combined_score=171.70: E2E RL=864.7ms [GRPO=440.9, FwdOnly=94.2, ELM=329.3], cold_TTFT=187.0ms, cached_TTFT=110.2ms, DSpark=109.55, T=1=80.92!). GUARANTEED ITER-1 WIN (DO THIS CLEANLY FIRST, ISOLATED!): Both R13 iter 3 & R14 iter 2 PROVED lowering the 64B-sector WMMA small-batch MoE gate in src/model/inkling2.zig from T>=48 down to T>=20 (or T>=16) immediately cuts cached_TTFT by ~7-8ms (110.2 -> ~102ms) with ZERO parity drift! Ship that FIRST without touching B=4 dedup MoE! THEN FOR ITERS 2-3: (1) Optimize B=4 lm_head (201024x2304 BF16, 926 MB read every verify & GRPO step!), gemv_attn_in_b, gemv_gated_wo_b, and T=1/B=4 SConv/norm/attention kernels (keep exact FP32 accumulation so dspark_parity_ok=true and T=1-vs-PF <= 0.020!). (2) Optimize remaining T=128/148 ELM FwdBwd (329.3ms) & FwdOnly (94.2ms) non-MoE ops (SConv bwd, QKV/Wo, norm/RoPE fusion). MUST keep dspark_parity_ok=true, T=1-vs-PF < 0.025, Paris canary > -1.5, Peak VRAM < 22.5 GiB!"
      ;;
    train-fa2-r15)
      echo "FINAL ROUND 15 — BIGGEST PRIZE LEFT: 12K P=3 TRAINING (6.53s / 1883 tok/s -> >2100 tok/s!) + 64K DECATTN (3.21ms -> <2.3ms)! (Round 14 hit combined_score=171.70: Train P=3=6.53s [48x MoE-128 Chunk-16=3.41s (52.3%, 64.6 TFLOP/s!), 40x SWA-1024 FA2=0.84s (12.8%), 48x Attn Linear+Ops=0.75s, 8x Global FA2=0.64s (9.8%, 50.7 TFLOP/s), CE-30=0.31s, MsgGate=0.28s], 64K DecAttn=3.21ms!). HUGE WIN #1: 48x MoE-128 Chunk-16 STILL takes 3.41s (52.3% of Train P=3)! Inspect kernels/attn_ops.hip's 64B-sector 2x-pipelined RDNA3 WMMA direct quantized NVFP4/MXFP8 MoE kernels (which sped up real FwdOnly 1.57x!) and bring direct quantized RDNA3 WMMA MoE fwd+bwd (or faster 64B-sector NVFP4/MXFP8 dequant + fused SwiGLU/gather/scatter without atomic regressions) to kernels/moe_quant.hip + src/kernels/moe_loss.zig! HUGE WIN #2: Optimize Global FA2 (0.64s, only 50.7 TFLOP/s) & SWA-1024 FA2 (0.84s) fwd/bwd AND 64K Split-K decode attention (3.21ms -> <2.3ms) in kernels/flash_attn_inkling.hip. HUGE WIN #3: Faster Chunked CE-30 (0.31s) in kernels/loss_optim.hip. MUST pass all 7/7 FP64 guards-oracle checks and Peak VRAM < 22.5 GiB!"
      ;;
  esac
}

run_lane_worker() {
  local lane="$1"
  local wt="$WT_ROOT/$lane"
  local files
  files="$(lane_files "$lane")"
  local focus
  focus="$(lane_focus "$lane")"

  local eval_mode eval_flag
  eval_mode="$(lane_eval_mode "$lane")"
  if [[ "$eval_mode" == "real" ]]; then
    eval_flag="--real"
    export AR_SYNTHETIC=0
  else
    eval_flag="--synthetic"
    export AR_SYNTHETIC=1
  fi

  cd "$wt"
  export AR_SEQ_LEN
  trap 'echo "[lane:$lane] Stopping cleanly."; exit 130' INT TERM

  echo "[$(date '+%F %T')] Lane '$lane' started in $wt (ITERS=$ITERS, MODE=$eval_mode, SEQ=$AR_SEQ_LEN)"
  echo "[$(date '+%F %T')] Owned files: $files"

  # Ensure lane has a baseline in its own .auto/log.jsonl
  if [[ ! -f "$wt/.auto/log.jsonl" ]] || ! grep -q '"status": "baseline"' "$wt/.auto/log.jsonl"; then
    python3 .auto/run_experiment.py baseline "$eval_flag" --description "lane-${lane}-baseline"
  fi

  for iter in $(seq 1 "$ITERS"); do
    local ts iter_log meta_file
    ts="$(date +%Y%m%d-%H%M%S)"
    iter_log="$LOG_DIR/${lane}-iter-${iter}-${ts}.log"
    meta_file="$wt/.auto/next_experiment.json"
    rm -f "$meta_file"

    echo ""
    echo "[lane:$lane | iter $iter/$ITERS] $(date '+%F %T') invoking agy..."

    local prompt
    prompt="$(cat <<EOF
You are worker lane \`$lane\` in a parallel 3-lane autonomous optimization swarm for \`inkling-tinker-zig\` on AMD RX 7900 XTX (gfx1100, ROCm 10.2).

STRICT LANE OWNERSHIP (NEVER edit files outside your lane!):
- Your ONLY editable files: $files
- Your optimization mission: $focus

Instructions:
1. Read \`.auto/prompt.md\`, \`.auto/ideas.md\`, \`.auto/leaderboard.md\`, and \`.auto/dead_ends.md\` (if present).
2. Inspect your owned files and implement ONE focused, clean optimization inside your owned files ONLY.
3. Verify it compiles cleanly with \`~/.local/bin/zig build -Doptimize=ReleaseFast && ~/.local/bin/zig build ar-bins -Doptimize=ReleaseFast\`.
4. DO NOT run \`.auto/run_experiment.py\`, DO NOT run GPU tests/benchmarks (\`test-model\`, \`guards-oracle\`, \`bench-*\`), DO NOT write ad-hoc Python hipRTC compile scripts or \`glob('/usr/lib/**')\`, DO NOT run \`git commit\`, and NEVER touch \`tests/\`, \`.auto/checks.sh\`, or files owned by other lanes. The harness runs all GPU benchmarks and full FP64/Zig checks automatically right after you exit!
5. As soon as \`zig build -Doptimize=ReleaseFast && zig build ar-bins -Doptimize=ReleaseFast\` succeeds, immediately write \`.auto/next_experiment.json\` and EXIT:
   {"description": "<short 3-8 word summary>", "hypothesis": "<why this improves your target metric>", "learning": "<takeaway from prior runs>"}
EOF
)"

    local cmd=("$AGY_BIN" -p "$prompt" --print-timeout "$AGY_TIMEOUT")
    if [[ -n "$AGY_EFFORT" ]]; then
      cmd+=(--effort "$AGY_EFFORT")
    fi
    read -r -a perms_arr <<< "$AGY_PERMS"
    cmd+=("${perms_arr[@]}")
    if [[ -n "$AGY_MODEL" ]]; then
      cmd+=(--model "$AGY_MODEL")
    fi

    set +e
    "${cmd[@]}" >"$iter_log" 2>&1
    local rc=$?
    set -e

    if [[ "$rc" -ne 0 ]]; then
      echo "[lane:$lane | iter $iter] agy rc=$rc — reverting partial edits."
      tail -n 15 "$iter_log" || true
      git checkout -- kernels src tests 2>/dev/null || true
      git clean -fd -- kernels src 2>/dev/null || true
      continue
    fi

    # Enforce lane file ownership: revert any accidental out-of-lane edits
    local changed outside=0
    changed="$(git status --porcelain -- kernels src | awk '{print $2}')"
    if [[ -z "$changed" ]]; then
      echo "[lane:$lane | iter $iter] No edits made. Tail of log:"
      tail -n 12 "$iter_log" || true
      continue
    fi
    for f in $changed; do
      if [[ " $files " != *" $f "* ]]; then
        echo "[lane:$lane | iter $iter] Out-of-lane file modified ($f) — reverting it!"
        git checkout -- "$f" 2>/dev/null || rm -f "$f"
        outside=1
      fi
    done
    if [[ -z "$(git status --porcelain -- kernels src)" ]]; then
      echo "[lane:$lane | iter $iter] Only out-of-lane edits existed — skipping."
      continue
    fi

    local desc="${lane}-iter-${iter}" hyp="" lrn=""
    if [[ -f "$meta_file" ]]; then
      eval "$(python3 - "$meta_file" <<'PY'
import json, shlex, sys
try:
    d = json.load(open(sys.argv[1]))
    print("desc=" + shlex.quote(str(d.get("description") or "")[:120]))
    print("hyp=" + shlex.quote(str(d.get("hypothesis") or "")[:300]))
    print("lrn=" + shlex.quote(str(d.get("learning") or "")[:300]))
except Exception:
    pass
PY
)"
      rm -f "$meta_file"
    fi

    echo "[lane:$lane | iter $iter] Evaluating ($eval_mode, acquires GPU lock only during bench/checks): $desc"
    set +e
    python3 .auto/run_experiment.py run "$eval_flag" --seq-len "$AR_SEQ_LEN" \
      --description "[$lane] $desc" --hypothesis "$hyp" --learning "$lrn"
    local jrc=$?
    set -e
    echo "[lane:$lane | iter $iter] Verdict rc=$jrc (0=keep, 2=discard, 1=crash/checks_failed)"
  done

  echo "[$(date '+%F %T')] Lane '$lane' completed $ITERS iterations."
  python3 .auto/run_experiment.py status
}

cmd_start() {
  if [[ -n "$(git status --porcelain -- kernels src tests build.zig .auto/measure.sh .auto/checks.sh .auto/run_experiment.py)" ]]; then
    echo "ERROR: Uncommitted changes in repo. Commit your checkpoint first so all swarm worktrees branch from the same baseline:" >&2
    echo "  git add build.zig .gitignore src/ tests/ .auto/ && git commit -m 'chore: swarm baseline checkpoint'" >&2
    exit 1
  fi

  mkdir -p "$WT_ROOT" "$PID_DIR" "$LOG_DIR"
  local base_ref
  base_ref="$(git rev-parse HEAD)"

  for lane in "${LANES[@]}"; do
    local wt="$WT_ROOT/$lane"
    local br="auto/$lane"
    if [[ ! -d "$wt" ]]; then
      git branch -f "$br" "$base_ref" >/dev/null
      git worktree add "$wt" "$br" >/dev/null
      # Start each worktree with a clean synthetic segment log
      rm -f "$wt/.auto/log.jsonl" "$wt/.auto/leaderboard.md" "$wt/.auto/dead_ends.md"
    fi
    # Skip if already running
    if [[ -f "$PID_DIR/$lane.pid" ]] && kill -0 "$(cat "$PID_DIR/$lane.pid")" 2>/dev/null; then
      echo "Lane '$lane' already running (PID $(cat "$PID_DIR/$lane.pid"))"
      continue
    fi
    nohup "$0" _worker "$lane" >"$LOG_DIR/${lane}.master.log" 2>&1 &
    local pid=$!
    echo "$pid" >"$PID_DIR/$lane.pid"
    echo "Started lane '$lane' (PID $pid) | worktree: .auto/swarm/worktrees/$lane | log: .auto/swarm/logs/${lane}.master.log"
  done

  echo ""
  echo "All ${#LANES[@]} parallel lanes launched! Monitor with:"
  echo "  watch -n 10 './.auto/swarm_agy.sh status'"
}

cmd_status() {
  echo "=== Inkling-2-Mini Multi-Lane Swarm Status ==="
  for lane in "${LANES[@]}"; do
    local wt="$WT_ROOT/$lane"
    local pid_state="STOPPED"
    if [[ -f "$PID_DIR/$lane.pid" ]]; then
      local pid
      pid="$(cat "$PID_DIR/$lane.pid")"
      if kill -0 "$pid" 2>/dev/null; then
        pid_state="RUNNING (PID $pid)"
      fi
    fi
    echo ""
    echo "--- Lane: $lane [$pid_state] (files: $(lane_files "$lane")) ---"
    if [[ -d "$wt" ]]; then
      (cd "$wt" && python3 .auto/run_experiment.py status 2>/dev/null || echo "  (initializing...)")
    else
      echo "  (worktree not created yet)"
    fi
  done
}

cmd_stop() {
  for lane in "${LANES[@]}"; do
    if [[ -f "$PID_DIR/$lane.pid" ]]; then
      local pid
      pid="$(cat "$PID_DIR/$lane.pid")"
      if kill -0 "$pid" 2>/dev/null; then
        kill "$pid" 2>/dev/null || true
        echo "Stopped lane '$lane' (PID $pid)"
      fi
      rm -f "$PID_DIR/$lane.pid"
    fi
  done
}

cmd_merge() {
  echo "Merging kept commits from all lanes into $(git rev-parse --abbrev-ref HEAD)..."
  for lane in "${LANES[@]}"; do
    local br="auto/$lane"
    if git show-ref --verify --quiet "refs/heads/$br"; then
      local ahead
      ahead="$(git rev-list --count HEAD.."$br")"
      if [[ "$ahead" -gt 0 ]]; then
        echo "Merging $ahead commits from $br..."
        git merge --no-edit "$br"
      else
        echo "Lane $br has 0 new commits."
      fi
    fi
  done
  echo "Verifying combined merged stack on GPU (synthetic 12K + full FP64 guards)..."
  python3 .auto/run_experiment.py run --synthetic --no-git --description "swarm-merged-combined"
  echo "To also verify on the real TML-d24-varloop-research checkpoint, run:"
  echo "  python3 .auto/run_experiment.py run --real --no-git --description 'swarm-merged-real-verify'"
}

cmd_clean() {
  cmd_stop
  for lane in "${LANES[@]}"; do
    local wt="$WT_ROOT/$lane"
    if [[ -d "$wt" ]]; then
      git worktree remove --force "$wt" 2>/dev/null || rm -rf "$wt"
    fi
    git branch -D "auto/$lane" 2>/dev/null || true
  done
  rm -rf "$SWARM_DIR"
  echo "Cleaned all swarm worktrees, logs, and branches."
}

case "${1:-status}" in
  start)   cmd_start ;;
  status)  cmd_status ;;
  stop)    cmd_stop ;;
  merge)   cmd_merge ;;
  clean)   cmd_clean ;;
  _worker) run_lane_worker "$2" ;;
  *)
    echo "Usage: $0 {start|status|stop|merge|clean}" >&2
    exit 1
    ;;
esac
