# Autoresearch: Inkling-2-Mini & VarLoop Zig/ROCm Tinker Backend Optimization

## Objective
Maximize end-to-end **speed and resource efficiency** of the `inkling-tinker-zig` Tinker backend on **AMD Radeon RX 7900 XTX (`gfx1100`, RDNA3 Wave32, 96 CUs, 23.98 GiB GDDR6 @ ~960 GB/s, ~122 TFLOP/s BF16 WMMA)** + Intel Core i5-10400 (6C/12T AVX2, 62 GiB DDR4) + Intel UHD 630 iGPU.

We jointly optimize:
1. **Real `TML-d24-varloop-research` Decode & Prefill Inference** (`sample()`, `HybridKvCache`, `flashAttnDecode`, `runSparseMoeForward`, checkpoint loading)
2. **Full-Architecture Training Kernels** (fast 12K `T=12,288` inner loop with exact `D=2304, H_q=24, H_kv=8, E=128, V=201024, 16.73 GiB` resident weights; confirm major milestones at full 64K via `AR_SEQ_LEN=65536`)
3. **VRAM / Arena / Bandwidth Efficiency** (strict `< 22.5 GiB` peak VRAM budget)

## Metrics
- **Primary**: `combined_score` (index, **higher is better**; Round-2 baseline = `100.0`)
  - Geometric-mean speedup over Round-2 baseline: `(r_train ** 0.45) * (r_decode ** 0.45) * (r_dk ** 0.10)`.
- **Secondary**: `decode_tok_s`, `decode_ms_tok`, `prefill_tok_s`, `dk_64k_48pass_ms`, `train_p3_tok_s`, `train_p3_step_s`, `attn_ops_ms`, `moe_nvfp4_ms`, `message_gate_ms`, `swa_fa2_ms`, `global_fa2_ms`, `ce_ms`, `real_fwdbwd_ms`, `ckpt_load_ms`, `peak_vram_gib`, `arena_hwm_mib`, `pcie_overlap_pct`, `roofline_decode_bw_pct`, `roofline_moe_pct`.

## How to Run (Atomic 1-Call Loop — Official Antigravity `/goal` & `/teamwork`)
1. Check current status, ideas, and dead ends:
   ```bash
   python3 .auto/run_experiment.py status
   ```
   Read `.auto/ideas.md` and `.auto/dead_ends.md` (if present) so you never repeat a failed idea.
2. Make **ONE focused code edit** inside `kernels/` or `src/`.
3. Run the **single atomic experiment command** (handles build, bench-first gating, correctness veto, MAD confidence, git commit/revert, leaderboard, and dead-end logging automatically):
   ```bash
   python3 .auto/run_experiment.py run \
     --description "short-what-you-changed" \
     --hypothesis "why this closes the top roofline gap" \
     --learning "key takeaway from previous run"
   ```
   - **If worse/equal (`discard`) or `crash`:** `run_experiment.py` immediately reverts `kernels/` and `src/` (skipping slow checks) and appends the lesson to `.auto/dead_ends.md`.
   - **If better (`keep`) and `.auto/checks.sh` passes:** `run_experiment.py` automatically commits `kernels/` + `src/` and updates `.auto/log.jsonl` & `.auto/leaderboard.md`.
   - **Never manually `git commit` or `git revert` code edits** during the loop—let `run_experiment.py` own keep/discard deterministically!
   - **Never stop to ask "should I continue?"** inside a `/goal` run: update `.auto/ideas.md` and `What's Been Tried`, pick the next highest roofline-gap hypothesis, and keep iterating.

*(Underlying scripts: `./.auto/measure.sh` emits `TIMING` + `METRIC` lines; `./.auto/checks.sh` enforces `tests/` immutability + `guards-oracle` FP64 checks + `verify_math_ref.py` + all 5 live GPU Zig test suites.)*

## Exploration Strategy (Roofline-Guided, Lucebox / Splash / Strata / AutoKernel Style)
1. **Attack the largest gap-to-roofline × time share first:**
   - Look at `roofline_decode_bw_pct` (baseline **~0.4% of 960 GB/s!**) and `message_gate_ms` / `attn_ops_ms` / `dk_64k_48pass_ms`.
   - Do NOT waste cycles tuning an op already at >50% of roofline while a 2% roofline bottleneck dominates wall time.
2. **Model-specific & shape-specific fusion (Splash / Lucebox):**
   - Hardcode/specialize exact Inkling-2-Mini dimensions (`D=2304, I=1152, H_q=24, H_kv=8, D_h=128, R=64`).
   - Eliminate VRAM round-trips (fused quantized GEMV for `T=1`, fused projections, fused epilogues) and eliminate CPU-GPU syncs (`hipStreamSynchronize`) inside decode/MoE loops.
3. **Verify mathematical exactness:** Never approximate away softcaps, sinks, relative biases, prefix-pinning, or L2 clips. Every kernel change must pass `guards-oracle` (FP64 CPU reference on non-aligned/boundary shapes).
4. **Update `.auto/ideas.md` and `What's Been Tried` below** with concrete measurements and dead-end lessons so future iterations never thrash.

## Files in Scope
- `kernels/flash_attn_inkling.hip` — Wave32 RDNA3 FlashAttention-2 fwd/bwd + single-token decode (`flash_attn_decode`)
- `kernels/attn_ops.hip` — RMSNorm, V-RMSNorm, L2Clip/LogScale, Static & Dynamic 4-tap ShortConv, GatedOutput
- `kernels/moe_quant.hip` — NVFP4 & MXFP8 dequant, Top-8 Sigmoid Router, Chunk-16 Gather/Scatter, Softcapped SwiGLU
- `kernels/loop_res.hip` — Block AttnRes + Rank-64 Loop MessageGate
- `kernels/loss_optim.hip` — Fused Softcap-30 Cross-Entropy, Tinker RL losses, AdamW & Muon NS-5
- `src/kernels/attn.zig`, `src/kernels/moe_loss.zig` — Zig HIP kernel launch wrappers
- `src/rocm/` — `hip.zig`, `hiprtc.zig`, `hipblaslt.zig`, `arena.zig`, `tier_cache.zig`
- `src/model/` — `inkling2.zig` (main forward/backward/decode graph), `kv_cache.zig`, `safetensors.zig`, `soft_prompt.zig`, `config.zig`
- `src/hetero/` — `cpu_embed.zig`, `elm_memory.zig`, `igpu_vulkan.zig`
- `src/server/`, `src/main.zig` — Tinker HTTP server & async GPU scheduler

## Off Limits
- **`tests/`** — Never modify or weaken any test, oracle, or benchmark in `tests/` (`.auto/checks.sh` enforces this).
- **`docs/`** — Reference specs only.
- **`.auto/checks.sh`** — Never weaken correctness guards.

## Constraints
- Peak VRAM MUST stay `< 22.5 GiB` (RX 7900 XTX has `23.98 GiB` total).
- Zero runtime `hipMalloc` in the 64K training arena path; no memory leaks.
- All 6 `guards-oracle` FP64 checks, `verify_math_ref.py`, and all 5 Zig suites (`test-rocm`, `test-attn`, `test-moe`, `test-model`, `test-server`) must pass.
- Real checkpoint (`~/.cache/huggingface/hub/models--thinkingmachines--TML-d24-varloop-research/snapshots/422ff4f8301c1e26ffbc3ec999a16f4bb450e78c`) must remain deterministic and finite.

## What's Been Tried
- **Round 1 Merged Baseline (`300196e` + MXFP8 `[1,32]` fix + Guard 7 — RX 7900 XTX, `T=12,288` + real `TML-d24-varloop-research`):**
  - `combined_score = 100.0` (Round-2 geometric-mean baseline)
  - `dk_64k_48pass_ms = 3.12 ms` (Global 64K = `320 us`, **87% of 960 GB/s** via Split-K FlashDecoding — already near roofline!)
  - `message_gate_ms = 2.90 ms` @ 12K (`96x = 0.28 s`, `13.3x` faster via single-kernel RDNA3 WMMA!)
  - `decode_tok_s = 21.92 tok/s` (`45.6 ms/tok`, **only 3.8% of 960 GB/s!**) — MoE is now selective 8-expert zero-sync, so **dense `T=1` GEMVs (`wq/wk/wv/wr/gate/sink/wo/lm_head`) and ~1,200 small kernel launches/token** are the new #1 decode bottleneck!
  - `train_p3_step_s = 16.48 s` (`746 tok/s` @ 12K; `90.80 s` @ 64K): top costs are **`48x Attn Linear+Ops` (36.3%)**, **`48x MoE-128 Chunk-16` (27.3%)**, **`40x SWA-1024 FA2` (17.4%)**, **`8x Global FA2` (7.9% @ 12K / 43% @ 64K)**, **`Chunked CE-30` (7.4%)**.
  - `peak_vram_gib = 19.79 GiB` (< 22.5 GiB), `ckpt_load_ms = 1508 ms`.
  - All 7 `guards-oracle` checks (including `moe_decode_t1_all_fmts` on BF16/NVFP4/MXFP8 `[1,32]`) pass!
