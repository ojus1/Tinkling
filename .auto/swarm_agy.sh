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

LANES=("dspark-http-r16" "verify-grpo-r16" "train-fa2-r16")

lane_files() {
  case "$1" in
    dspark-http-r16) echo "kernels/dspark.hip src/model/dspark.zig src/model/prefix_kv_cache.zig src/server/chat_api.zig src/server/tokenizer.zig src/server/http.zig" ;;
    verify-grpo-r16) echo "kernels/attn_ops.hip src/model/inkling2.zig src/model/kv_cache.zig src/rocm/hip.zig src/main.zig" ;;
    train-fa2-r16)   echo "kernels/flash_attn_inkling.hip src/kernels/attn.zig kernels/loop_res.hip kernels/moe_quant.hip kernels/loss_optim.hip src/kernels/moe_loss.zig src/rocm/hipblaslt.zig" ;;
  esac
}

lane_eval_mode() {
  case "$1" in
    dspark-http-r16) echo "real" ;;
    verify-grpo-r16) echo "real" ;;
    train-fa2-r16)   echo "real" ;;
  esac
}

lane_focus() {
  case "$1" in
    dspark-http-r16)
      echo "PUSH DSPARK PAST 122+ TOK/S & LIVE HTTP TPS > 118 / CACHED TTFT < 92ms! (Round 15 hit combined_score=177.51: DSpark=109.37 tok/s [propose=1.35ms, avg_tok/step=2.21!], agentic_TPS=108.75, AIME25_TPS=109.32 [TTFT=118.8ms], cold_TTFT=182.7ms, cached_TTFT=102.8ms w/ 709 hits, Peak VRAM=20.38 GiB!). HUGE IMMEDIATE FINDING #1: Notice DSpark avg_tok/step dipped from 2.58-2.67 down to 2.21-2.38 after Round-15's dspark_rnn_static_m3 / 4-WG/CU 2-row LM head / Cauchy-Schwarz Markov pruning! Audit kernels/dspark.hip + src/model/dspark.zig carefully (check precision/indexing/prune threshold in dspark_rnn_static_m3, dspark_rnn_dyn_gemv, dspark_m3_lm_head_fused_k0_i8, dspark_folded_argmax_stage1_i8) — restoring exact >=2.58-2.67 avg_tok/step at 1.35ms propose gives an instant +10-15% DSpark & HTTP TPS jump! HUGE WIN #2: Snapshot the tiny 3-layer dspark_kv (~12 MiB) inside PrefixKvCache so Turn-2/Turn-3 multi-turn cached HTTP requests restore full DSpark KV without cold-start, cutting cached_TTFT < 92ms and boosting agentic_TPS! HUGE WIN #3: Test whether fusing commitTargetTaps + proposeBlock or pipelining SSE/BPE/HTTP cuts cold_TTFT < 170ms & pushes AIME25_TPS > 118! NEVER use W4A16/INT4 on draft lm_head (proven to hurt avg_tok/step). MUST keep dspark_parity_ok=true, cached_tokens_total>=400, Peak VRAM < 22.5 GiB!"
      ;;
    verify-grpo-r16)
      echo "HUGE LEVER: B=4 VERIFY (21.7ms = 94% of DSpark!) + GRPO G=4 (442.8ms = 57% of E2E RL!) + ELM FWDBWD (242.6ms -> <195ms)! (Round 15 hit combined_score=177.51: E2E RL=779.1ms [GRPO=442.8, FwdOnly=93.5, ELM=242.6], cold_TTFT=182.7ms, cached_TTFT=102.8ms, DSpark=109.37, T=1=81.14!). HUGE WIN #1: Attack the 21.7ms B=4 verify & 442.8ms GRPO G=4 path (controls >50% of combined_score!): inspect kernels/attn_ops.hip for B=4 moe_decode_w13_swiglu_dedup_b, moe_decode_w2_reduce_dedup_b, gemv_attn_in_b, gemv_gated_wo_b, and B=4 lm_head + argmax! Remember: keep LDS STRICTLY <= 16 KiB on B<=4 kernels so CU occupancy stays max! Apply 64B-sector coalesced loads, fuse B=4 lm_head + online max/sumexp greedy/sample (eliminates writing/reading [4, 201024] FP32 logits!), or fuse router+topk+dedup! Cutting B=4 verify 21.7 -> 18.0ms jumps DSpark to 130+ tok/s AND GRPO G=4 to <375ms! HUGE WIN #2: Now that in-arena activation cache eliminated forward recompute in ELM FwdBwd (242.6ms), optimize the remaining backward bottlenecks (moe_small_batch_bwd_w2_fused, moe_small_batch_bwd_w13_scatter, SConv bwd, attn/norm bwd) to push ELM FwdBwd < 200ms and E2E RL Step < 680ms! HUGE WIN #3: Push FwdOnly (<85ms), cold_TTFT (<170ms), cached_TTFT (<92ms), and T=1 (>84 tok/s). MUST keep dspark_parity_ok=true, T=1-vs-PF < 0.025, Paris canary > -1.5, Peak VRAM < 22.5 GiB!"
      ;;
    train-fa2-r16)
      echo "MASSIVE UNTAPPED PRIZE: 48x MoE-128 Chunk-16 IN 12K P=3 TRAINING (3.45s = 52.6% OF TRAIN P=3 @ ONLY 62.7 TFLOP/S!) + SWA/GLOBAL FA2 (1.48s) + 64K DECATTN (3.14ms)! (Round 15 hit combined_score=177.51: Train P=3=6.56s / 1874 tok/s [MoE=3.45s (52.6%, 62.7 TFLOP/s!), SWA FA2=0.84s (12.9%), AttnLin=0.75s, Global FA2=0.64s (9.8%, 52.1 TFLOP/s), CE-30=0.30s, MsgGate=0.28s], 64K DecAttn=3.14ms!). HUGE WIN #1: Notice 48x MoE-128 Chunk-16 STILL dequantizes 16 experts to BF16 VRAM + calls 128 hipBLASLt GEMMs + separate gather/swiglu/scatter (and Round 15's 4x LUT dequant actually dipped MoE 64.8 -> 62.7 TFLOP/s!). Look at how kernels/attn_ops.hip's 64B-sector 2x-pipelined RDNA3 WMMA direct quantized NVFP4/MXFP8 MoE achieved 1.57x speedup on real T=128 without materializing BF16 weights! Build direct quantized RDNA3 WMMA NVFP4/MXFP8 MoE fwd+bwd in kernels/moe_quant.hip + src/kernels/moe_loss.zig (or secondary-stream dequant-GEMM overlap + faster vectorized dequant/fused SwiGLU/gather/scatter) to slash 48x MoE-128 from 3.45s -> <2.5s (>2200 tok/s Train P=3 -> +6-9% combined_score!). HUGE WIN #2: Push Global FA2 (52.1 -> 65+ TFLOP/s), SWA-1024 FA2 (0.84 -> <0.70s), and 64K Split-K DecAttn (3.14 -> <2.2ms) in kernels/flash_attn_inkling.hip. MUST pass all 7/7 FP64 guards-oracle checks and Peak VRAM < 22.5 GiB!"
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
