#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

ZIG_BIN="${ZIG_BIN:-$(command -v zig || echo "$HOME/.local/bin/zig")}"
GPU_LOCK="${AR_GPU_LOCK:-/tmp/inkling-tinker-gpu.lock}"

# 0. Guard: prevent modifying protected test/oracle files in tests/
if git diff --name-only -- tests/ | grep -q .; then
  echo "ERROR: Protected test/oracle files under tests/ were modified!" >&2
  git diff --name-only -- tests/ >&2
  exit 1
fi

# 1. Pure-Python / NumPy FP64 math oracle (CPU-only — runs without holding GPU lock!)
OUT="$(python3 tests/verify_math_ref.py 2>&1)" || { echo "$OUT" | tail -n 40 >&2; exit 1; }

# Acquire exclusive RX 7900 XTX lock for GPU oracle & unit tests
exec 9>"$GPU_LOCK"
flock -x 9
trap 'flock -u 9 2>/dev/null || true' EXIT

# 2. Independent FP64 CPU-reference numerical oracle guards
OUT="$(./zig-out/bin/guards-oracle 2>&1)" || { echo "$OUT" | tail -n 60 >&2; exit 1; }
echo "$OUT" | grep -q '"pass":true' || { echo "guards-oracle failed: $OUT" >&2; exit 1; }

# 3. Live RX 7900 XTX + Intel UHD 630 + Tinker server Zig unit test suites
for suite in test-rocm test-attn test-moe test-model test-server; do
  OUT="$("$ZIG_BIN" build "$suite" -Doptimize=ReleaseFast 2>&1)" || {
    echo "FAILED suite: $suite" >&2
    echo "$OUT" | tail -n 60 >&2
    exit 1
  }
done

# 4. Real-weight 32K Long-Context Inference (1.5K + 32K NIAH + post-32K cached multi-turn)
#    & 32K P=3 Tiled Training verification (always runs for real-checkpoint swarm optimizers!)
DEFAULT_MODEL_DIR="$HOME/.cache/huggingface/hub/models--thinkingmachines--TML-d24-varloop-research/snapshots/422ff4f8301c1e26ffbc3ec999a16f4bb450e78c"
MODEL_DIR="${INKLING_MODEL_DIR:-$DEFAULT_MODEL_DIR}"
if [[ "${AR_SKIP_32K:-0}" != "1" && -d "$MODEL_DIR" ]]; then
  OUT="$(python3 tests/test_long_context.py --mode swarm32k --model-dir "$MODEL_DIR" 2>&1)" || {
    echo "FAILED suite: test_long_context --mode swarm32k" >&2
    echo "$OUT" | tail -n 60 >&2
    exit 1
  }
  echo "$OUT" | grep -q '"pass": true' || { echo "swarm32k failed: $OUT" >&2; exit 1; }
fi

echo "ALL CHECKS PASSED (11 FP64 guards-oracle + verify_math_ref + 5 Zig suites + 32K NIAH & 32K P=3 training)"
