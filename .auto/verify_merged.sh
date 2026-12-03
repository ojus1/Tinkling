#!/usr/bin/env bash
# Full-Length Combination + Verification Gate (runs after EVERY consolidated swarm merge!):
#   1. Build ReleaseFast server + ar-bins
#   2. Full ./.auto/checks.sh (verify_math_ref + 11 FP64 guards-oracle + 5 Zig suites + 32K NIAH & 32K P=3 training)
#   3. Full 12/12 tests/test_agentic_evals.py (OpenAI/Anthropic + grammar + BFCL v4 + 3/3 AIME 2025)
#   4. Full-length 64K + 128K Exact NIAH + Post-128K recovery + Full 128K (T=131,072, P=3) Real-Weight Training
#   5. Steady-state real-checkpoint AR_SYNTHETIC=0 ./.auto/measure.sh
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

ZIG_BIN="${ZIG_BIN:-$(command -v zig || echo "$HOME/.local/bin/zig")}"
DEFAULT_MODEL_DIR="$HOME/.cache/huggingface/hub/models--thinkingmachines--TML-d24-varloop-research/snapshots/422ff4f8301c1e26ffbc3ec999a16f4bb450e78c"
MODEL_DIR="${INKLING_MODEL_DIR:-$DEFAULT_MODEL_DIR}"

echo "=== [1/5] Building ReleaseFast server + ar-bins ==="
"$ZIG_BIN" build -Doptimize=ReleaseFast
"$ZIG_BIN" build ar-bins -Doptimize=ReleaseFast

echo "=== [2/5] Running full ./.auto/checks.sh (11 FP64 guards + 5 Zig suites + 32K NIAH & 32K P=3 train) ==="
./.auto/checks.sh

echo "=== [3/5] Running full 12/12 tests/test_agentic_evals.py (BFCL v4 + 3/3 AIME 2025) ==="
python3 tests/test_agentic_evals.py --model-dir "$MODEL_DIR"

echo "=== [4/5] Running full-length 64K + 128K Exact NIAH + Full 128K P=3 Training ==="
python3 tests/test_long_context.py --mode full128k --model-dir "$MODEL_DIR"

echo "=== [5/5] Running steady-state real-checkpoint ./.auto/measure.sh ==="
AR_SYNTHETIC=0 ./.auto/measure.sh

echo "=== FULL-LENGTH 128K COMBINATION + VERIFICATION GATE PASSED ==="
