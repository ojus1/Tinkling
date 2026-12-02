# Optimization Ideas Backlog (Round 5 — Roofline-Prioritized)

## Completed in Rounds 1–4 (DO NOT redo!)
- [x] Split-K FlashDecoding (`122.94 -> 3.12 ms`), single-kernel WMMA MessageGate, selective 8-expert `T=1` MoE, Wave32 `T=1` GEMVs, GPU FP64 greedy argmax, HIP Graph 2-slot capture/replay (`2.28 -> 69.72 tok/s` real ckpt = `30.6x` = `375 GB/s` actual 5.38 GB/tok weight BW).
- [x] Phase-split FA2 + `launch_bounds(256)` + reg `dO` + FP32 `sRS` (`12K SWA: 2.87 -> 0.96s`, `Global: 1.31 -> 0.71s`, `64K P=3: 114.2 -> 56.8s`!).
- [x] `hipBLASLt` Tensile prewarm + vectorized `attn_ops.hip` (`48x Attn Linear+Ops: 6.34 -> 0.76s`) + `vec16` NVFP4/MXFP8 dequant (`73.1 TFLOP/s` MoE @ 64K).

## Tier 1 — Round 5 High-Confidence Targets

- [ ] **Targeted Large-GEMM `hipBLASLt` Top-24 Autotune (`src/rocm/hipblaslt.zig`) — PROVEN `3.8x` CE-30 WIN!**
  - In Round 3, top-24 heuristic autotuning cut `Chunked CE-30` from **`1.23s -> 0.32s`** (`-0.91s` at 12K, `-4.7s` at 64K!) because `hipBLASLt` heuristic #0 is terrible for `M=1024, V=201024, D=2304`!
  - Gate `can_autotune` STRICTLY to **`key.m >= 256` and `key.m * key.n * key.k >= 500_000_000`** (NEVER `m < 256` prefill!), so `s_pf` prefill (`m=64/128`) has ZERO stall and ZERO timing artifact while `CE-30` (`m=1024, V=201024`) AND `MoE-128 Chunk-16` (`m~768, D=2304`) get optimal Tensile algos!

- [ ] **Saturate All 96 CUs on `T=1` Decode (`kernels/attn_ops.hip` + `src/model/inkling2.zig`)**
  - Real `T=1` decode reads `5.38 GB/tok` in `14.34 ms` = `375 GB/s` (47% of achievable 800 GB/s).
  - `gemv_gated_wo_t1` launches only `2304/32 = 72` blocks on 96 CUs (25% CUs idle across 48 layers!) -> switch to `16 rows/block` (144 blocks) or 2-way Split-K.
  - `flash_attn_decode_graph_t1` launches only `H_q = 24` blocks on 96 CUs -> GQA=3 grouped multi-warp or Split-K inside the HIP Graph!

- [ ] **MoE-128 Chunk-16 Training (`3.60s = 45.4%` of 12K!) (`kernels/moe_quant.hip`) & Further FA2 Backward (`kernels/flash_attn_inkling.hip`)**
  - Optimize `moe_scatter_add_fwd/bwd`, `moe_gather_bwd_add`, `moe_chunk_build_map` (reduce `atomicAdd` contention / vectorize `f32x4`).
  - Push `flash_attn_bwd` even faster beyond `afdabd8` (`40x SWA: 0.96s`, `8x Global: 0.71s`).

## Dead Ends (DO NOT repeat!)
- Never run `hipBLASLt` live autotune on `key.m < 256` (stalls prefill `s_pf` and trips timing guard).
- Swizzled 32-bit LDS transpose in FA2 (`-1.34%`) and `Bc=64` LDS in `bwd_dq` (`-0.84%`) regressed.
- Parallel-`K_top` W2 (`-3.63%`), zero-LDS LUT NVFP4 (`-0.50%`), and naive `f32x4` CE (`-0.19%`) regressed.
