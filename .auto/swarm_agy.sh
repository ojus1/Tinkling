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
AGY_EFFORT="${AGY_EFFORT:-high}"
AGY_TIMEOUT="${AGY_TIMEOUT:-18m}"
AGY_MODEL="${AGY_MODEL:-}"
AGY_PERMS="${AGY_PERMS:---dangerously-skip-permissions}"
AR_SYNTHETIC="${AR_SYNTHETIC:-1}"
AR_SEQ_LEN="${AR_SEQ_LEN:-12288}"

SWARM_DIR="$ROOT/.auto/swarm"
WT_ROOT="$SWARM_DIR/worktrees"
PID_DIR="$SWARM_DIR/pids"
LOG_DIR="$SWARM_DIR/logs"

LANES=("decode-bw-r4" "fa2-bwd-r4" "moe-decode-r4")

lane_files() {
  case "$1" in
    decode-bw-r4)  echo "kernels/attn_ops.hip src/model/inkling2.zig src/model/kv_cache.zig src/rocm/hip.zig" ;;
    fa2-bwd-r4)    echo "kernels/flash_attn_inkling.hip src/kernels/attn.zig" ;;
    moe-decode-r4) echo "kernels/moe_quant.hip kernels/loss_optim.hip kernels/loop_res.hip src/kernels/moe_loss.zig" ;;
  esac
}

lane_eval_mode() {
  case "$1" in
    decode-bw-r4)  echo "real" ;;
    fa2-bwd-r4)    echo "synthetic" ;;
    moe-decode-r4) echo "real" ;;
  esac
}

lane_focus() {
  case "$1" in
    decode-bw-r4)
      echo "HIP Graph is already active, so real TML-d24-varloop-research T=1 decode (69.7 tok/s = 14.34 ms/tok, ~360 GB/s actual weight BW vs 960 GB/s peak GDDR6!) is now pure GPU kernel execution time. Push real decode from 69.7 -> 100-135+ tok/s! Top levers: (1) fuse gemv_lm_head_t1 + logits_greedy_stage1 (avoid 804 KB FP32 logits VRAM round-trip when greedy) + tune gemv_lm_head_t1 (926 MB weight read!) for >750 GB/s; (2) boost GDDR6 bandwidth of gemv_attn_in_t1, gemv_gated_wo_t1, msg_gate_down/mix_t1, block_attn_res_t1 (e.g. wider K-unroll, split-K on small-N projections, LDS/register reuse, fewer barriers, or fusing adjacent T=1 kernels inside the captured HIP Graph); (3) verify HIP Graph actually hits on EVERY decode step gen=1..16 (check pos_offset/kv_len device-scalar updates!)."
      ;;
    fa2-bwd-r4)
      echo "Optimize FlashAttention-2 backward & decode in kernels/flash_attn_inkling.hip and src/kernels/attn.zig: 40x SWA-1024 FA2 is 1.00s (12.5% of 12K) and 8x Global FA2 is 0.74s @ 12K / 21.3s (37.5%!) @ 64K where global_bwd_ms=2188ms is still 4.6x slower than global_fwd_ms=474ms! Attack flash_attn_bwd (bwd_dkdv and bwd_dq): fast exp2f softmax recomputation, WMMA tile/register tuning, lower LDS bank conflicts, and push dk_64k_48pass_ms from 3.23ms -> <= 2.90ms."
      ;;
    moe-decode-r4)
      echo "EVALUATES ON REAL CHECKPOINT! Attack BOTH the #1 training bottleneck (48x MoE-128 Chunk-16 = 3.61s = 44.9% of 12K train!) AND #2 training bottleneck (Chunked CE-30 = 1.23s = 15.3% of 12K / 6.53s @ 64K!) AND real T=1 NVFP4/MXFP8 MoE decode bandwidth! Top levers: (1) upgrade moe_decode_w13_swiglu_t1 and moe_decode_w2_reduce_t1 in kernels/moe_quant.hip from 1-row/warp to 2-4 rows/warp with 128-bit u32x4 loads & split-K/parallel-K_top (currently reads s_x/s_act once per single row + 16 __syncthreads barriers in w2!) -> huge real decode speedup from 69.7 -> 90+ tok/s!; (2) optimize Chunked CE-30 in kernels/loss_optim.hip (vectorized f32x4 + fast exp2f/tanh, or direct BF16 dLogits output); (3) optimize moe_scatter_add_fwd/bwd & moe_gather_bwd_add in kernels/moe_quant.hip (keep exact OCP [1,32] MXFP8 scales!)."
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
3. Verify it compiles cleanly with \`~/.local/bin/zig build ar-bins -Doptimize=ReleaseFast\`.
4. DO NOT run \`.auto/run_experiment.py\`, DO NOT run GPU tests/benchmarks (\`test-model\`, \`guards-oracle\`, \`bench-*\`), DO NOT write ad-hoc Python hipRTC compile scripts or \`glob('/usr/lib/**')\`, DO NOT run \`git commit\`, and NEVER touch \`tests/\`, \`.auto/checks.sh\`, or files owned by other lanes. The harness runs all GPU benchmarks and full FP64/Zig checks automatically right after you exit!
5. As soon as \`zig build ar-bins -Doptimize=ReleaseFast\` succeeds, immediately write \`.auto/next_experiment.json\` and EXIT:
   {"description": "<short 3-8 word summary>", "hypothesis": "<why this improves your target metric>", "learning": "<takeaway from prior runs>"}
EOF
)"

    local cmd=("$AGY_BIN" -p "$prompt" --effort "$AGY_EFFORT" --print-timeout "$AGY_TIMEOUT")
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
