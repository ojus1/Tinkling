#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

ZIG_BIN="${ZIG_BIN:-$(command -v zig || echo "$HOME/.local/bin/zig")}"

# 0. Guard: prevent modifying protected test/oracle files in tests/
if git diff --name-only -- tests/ | grep -q .; then
  echo "ERROR: Protected test/oracle files under tests/ were modified!" >&2
  git diff --name-only -- tests/ >&2
  exit 1
fi

# 1. Independent FP64 CPU-reference numerical oracle guards (non-aligned shapes, boundary-crossing SWA/Pin, MessageGate D=2304 R=64, Decode, CE)
OUT="$(./zig-out/bin/guards-oracle 2>&1)" || { echo "$OUT" | tail -n 60 >&2; exit 1; }
echo "$OUT" | grep -q '"pass":true' || { echo "guards-oracle failed: $OUT" >&2; exit 1; }

# 2. Pure-Python / NumPy FP64 math oracle
OUT="$(python3 tests/verify_math_ref.py 2>&1)" || { echo "$OUT" | tail -n 40 >&2; exit 1; }

# 3. Live RX 7900 XTX + Intel UHD 630 + Tinker server Zig unit test suites
for suite in test-rocm test-attn test-moe test-model test-server; do
  OUT="$("$ZIG_BIN" build "$suite" -Doptimize=ReleaseFast 2>&1)" || {
    echo "FAILED suite: $suite" >&2
    echo "$OUT" | tail -n 60 >&2
    exit 1
  }
done

echo "ALL CHECKS PASSED (guards-oracle + verify_math_ref + 5 Zig GPU/server suites)"
