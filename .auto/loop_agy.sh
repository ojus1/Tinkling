#!/usr/bin/env bash
# Headless overnight auto-research driver using the official Antigravity CLI (`agy`).
#
# Architecture (pi-autoresearch 2.0 + Agent-Judge Separation):
#   1. Each iteration gives `agy -p` a FRESH context reading `.auto/prompt.md`,
#      `.auto/ideas.md`, `.auto/leaderboard.md`, and `.auto/dead_ends.md`.
#   2. `agy` makes ONE focused edit in `kernels/` or `src/` and writes
#      `.auto/next_experiment.json` (description, hypothesis, learning).
#   3. This script (OUTSIDE `agy`) calls `.auto/run_experiment.py run`, which
#      runs `.auto/measure.sh` first, vetoes via `.auto/checks.sh` on improvements,
#      computes MAD confidence, auto-commits keeps or auto-reverts discards/crashes,
#      and logs everything to `.auto/log.jsonl`, `.auto/leaderboard.md`, and `.auto/dead_ends.md`.
#
# Usage:
#   ./.auto/loop_agy.sh                          # 20 iterations, default model, high effort
#   ITERS=50 AGY_EFFORT=high ./.auto/loop_agy.sh
#   AGY_MODEL="<model-id>" ITERS=30 ./.auto/loop_agy.sh
#   AR_SYNTHETIC=1 ITERS=20 ./.auto/loop_agy.sh  # ultra-fast kernel-only loop (~6s bench)

set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

trap 'echo ""; echo "Interrupted — stopping loop cleanly."; exit 130' INT TERM

AGY_BIN="${AGY_BIN:-$(command -v agy || echo "$HOME/.local/bin/agy")}"
ITERS="${ITERS:-20}"
AGY_EFFORT="${AGY_EFFORT:-high}"
AGY_TIMEOUT="${AGY_TIMEOUT:-12m}"
AGY_MODEL="${AGY_MODEL:-}"
AGY_PERMS="${AGY_PERMS:---dangerously-skip-permissions}"
AR_SYNTHETIC="${AR_SYNTHETIC:-1}"
export AR_SYNTHETIC
LOG_DIR="$ROOT/.auto/runs"
mkdir -p "$LOG_DIR"

if ! command -v "$AGY_BIN" >/dev/null 2>&1; then
  echo "ERROR: agy CLI not found at '$AGY_BIN'" >&2
  exit 1
fi

# Safety check: require clean working tree on kernels/ and src/ before starting
if [[ -n "$(git status --porcelain -- kernels src tests)" ]]; then
  echo "ERROR: Uncommitted changes in kernels/, src/, or tests/. Commit your baseline checkpoint first:" >&2
  echo "  git add build.zig .gitignore src/ tests/ .auto/ && git commit -m 'chore: autoresearch checkpoint'" >&2
  exit 1
fi

# Ensure a baseline exists in .auto/log.jsonl
if [[ ! -f "$ROOT/.auto/log.jsonl" ]]; then
  echo "No baseline found in .auto/log.jsonl — recording verified baseline first..."
  python3 .auto/run_experiment.py baseline --description "initial-baseline"
fi

echo "=== Starting agy auto-research loop: ITERS=$ITERS EFFORT=$AGY_EFFORT TIMEOUT=$AGY_TIMEOUT ==="
python3 .auto/run_experiment.py status

for iter in $(seq 1 "$ITERS"); do
  TS="$(date +%Y%m%d-%H%M%S)"
  ITER_LOG="$LOG_DIR/iter-${iter}-${TS}.log"
  META_FILE="$ROOT/.auto/next_experiment.json"
  rm -f "$META_FILE"

  echo ""
  echo "--------------------------------------------------------------------------------"
  echo "[ITER $iter/$ITERS] $(date '+%F %T') — Invoking agy (log: .auto/runs/iter-${iter}-${TS}.log)"
  echo "--------------------------------------------------------------------------------"

  PROMPT="$(cat <<'EOF'
You are running ONE iteration of an autonomous performance & resource optimization loop for `inkling-tinker-zig` on AMD RX 7900 XTX (gfx1100, ROCm 10.2).

Instructions:
1. Read `.auto/prompt.md`, `.auto/ideas.md`, `.auto/leaderboard.md`, and `.auto/dead_ends.md` (if it exists).
2. Pick the SINGLE highest-impact untested hypothesis (prioritize largest RX 7900 XTX roofline gap × wall-time share; never repeat a failed idea from `.auto/dead_ends.md` without a structural fix).
3. Inspect the relevant source/kernel files and implement ONE focused, clean optimization editing ONLY files under `kernels/` or `src/`.
4. You may update `.auto/ideas.md` (check off tried items or add newly discovered ideas) and `.auto/prompt.md` ("What's Been Tried"), and you may run a quick compile check (`~/.local/bin/zig build ar-bins -Doptimize=ReleaseFast`) if helpful, but DO NOT run `.auto/run_experiment.py`, DO NOT run `git commit`, and NEVER touch `tests/` or `.auto/checks.sh`.
5. Before finishing, write `.auto/next_experiment.json` with valid JSON:
   {"description": "<short 3-8 word summary>", "hypothesis": "<why this closes the roofline gap>", "learning": "<takeaway from prior leaderboard/dead_ends>"}
EOF
)"

  AGY_CMD=("$AGY_BIN" -p "$PROMPT" --effort "$AGY_EFFORT" --print-timeout "$AGY_TIMEOUT")
  # Split AGY_PERMS safely
  read -r -a PERMS_ARR <<< "$AGY_PERMS"
  AGY_CMD+=("${PERMS_ARR[@]}")
  if [[ -n "$AGY_MODEL" ]]; then
    AGY_CMD+=(--model "$AGY_MODEL")
  fi

  set +e
  "${AGY_CMD[@]}" >"$ITER_LOG" 2>&1
  AGY_RC=$?
  set -e

  if [[ "$AGY_RC" -ne 0 ]]; then
    echo "[ITER $iter] agy exited with rc=$AGY_RC — reverting any partial edits and continuing..."
    git checkout -- kernels src tests 2>/dev/null || true
    git clean -fd -- kernels src 2>/dev/null || true
    tail -n 30 "$ITER_LOG" || true
    continue
  fi

  # Check if agy actually edited kernels/ or src/
  if [[ -z "$(git status --porcelain -- kernels src)" ]]; then
    echo "[ITER $iter] No edits made under kernels/ or src/ — skipping evaluation. Tail of log:"
    tail -n 15 "$ITER_LOG" || true
    continue
  fi

  # Extract metadata written by agy (with safe fallbacks)
  DESC="agy-iter-${iter}"
  HYP=""
  LRN=""
  if [[ -f "$META_FILE" ]]; then
    eval "$(python3 - "$META_FILE" <<'PY'
import json, shlex, sys
try:
    d = json.load(open(sys.argv[1]))
    print("DESC=" + shlex.quote(str(d.get("description") or "")[:120]))
    print("HYP=" + shlex.quote(str(d.get("hypothesis") or "")[:300]))
    print("LRN=" + shlex.quote(str(d.get("learning") or "")[:300]))
except Exception:
    pass
PY
)"
    DESC="${DESC:-agy-iter-${iter}}"
    rm -f "$META_FILE"
  fi

  echo "[ITER $iter] Evaluating via .auto/run_experiment.py: $DESC"
  RUN_ARGS=(run --description "$DESC" --hypothesis "$HYP" --learning "$LRN")
  if [[ "${AR_SYNTHETIC:-0}" == "1" ]]; then RUN_ARGS+=(--synthetic); fi
  if [[ -n "${AR_SEQ_LEN:-}" ]]; then RUN_ARGS+=(--seq-len "$AR_SEQ_LEN"); fi

  set +e
  python3 .auto/run_experiment.py "${RUN_ARGS[@]}"
  RUN_RC=$?
  set -e

  echo "[ITER $iter] Judge finished with rc=$RUN_RC (0=keep, 2=discard, 1=crash/checks_failed)"
done

echo ""
echo "=== Auto-Research Loop Complete ==="
python3 .auto/run_experiment.py status
