# Optimization Ideas Backlog (Round 7 — Structural Levers)

## Completed in Rounds 1–6 (DO NOT redo!)
- [x] Split-K FlashDecoding (`122.94 -> 3.10 ms`, 88% of 960 GB/s), single-kernel WMMA MessageGate, HIP Graph 2-slot capture/replay, GPU FP64 greedy argmax, 2x-pipelined `T=1` dense GEMVs, single-barrier `W2` + LDS E2M1 LUT + dual-acc + hoisted `o_scale` (`2.28 -> 83.19 tok/s` real ckpt = `36.5x`!).
- [x] Phase-split FA2 + `launch_bounds(256)` + reg `dO` + FP32 `sRS` + 128b LDS loads & V/dO prefetch (`64K global_bwd: 4437 -> 1662ms`, `64K P=3: 114.2 -> 47.20s`!).
- [x] `hipBLASLt` Tensile prewarm + gated `[256, 4096]` top-24 autotune (`48x Attn Linear+Ops: 6.34 -> 0.76s`, `Chunked CE-30: 1.23 -> 0.32s` @ 12K / `6.53 -> 1.71s` @ 64K!).
- [x] `vec16` NVFP4/MXFP8 dequant (`75.2 TFLOP/s` MoE @ 64K).

## Tier 1 — Round 7 Structural Levers (Micro-tweaks hit local walls in R6!)

- [ ] **Slash ~670 Serial Inter-Kernel Pipeline Drains in `T=1` HIP Graph (`kernels/attn_ops.hip` + `src/model/inkling2.zig`)**
  - Each of 48 layers launches ~14 serial kernels = ~670 drain bubbles (~2.5-3.0 ms/tok!).
  - Fuse adjacent `T=1` kernels: `sconv_static_res_t1 + block_attn_res_t1 + rmsnorm_f32_to_bf16_t1`, `msg_gate_mix_t1 + rmsnorm_f32_to_bf16_t1`, `moe_router_gemv_t1 + moe_router_topk_t1`, and upgrade `flash_attn_decode_graph_t1` (24 blocks -> GQA=3 grouped multi-warp/Split-K)!

- [ ] **Attack `#1` Training Bottleneck: `48x MoE-128 Chunk-16` (`50.7%` of 12K / `15.5s` of 64K!) (`kernels/moe_quant.hip` + `src/rocm/hipblaslt.zig`)**
  - Vectorize `moe_scatter_add_bwd_kernel` (still scalar 1-elem/iter!) with `u32x4` 8x-BF16 loads/stores.
  - Fuse `moe_chunk_build_map` (3 kernel launches -> 1 fused kernel) and optimize `moe_gather_bwd_add` / `moe_scatter_add_fwd`.
  - Check `HIPBLAS_COMPUTE_32F_FAST_16BF` or whether any MoE backward GEMMs are missing autotune in `src/rocm/hipblaslt.zig` (MUST pass all 7/7 FP64 guards!).

- [ ] **FlashAttention-2 Backward (`kernels/flash_attn_inkling.hip`) — `global_bwd = 1662ms` still `3.25x` slower than `fwd = 512ms`**
  - Fast `exp2f` (`LOG2E * score`) softmax recompute in `bwd_dkdv` & `bwd_dq` + register-cached `LSE`/`D` + ILP pipelining (avoid unioned LDS which regressed SWA `+0.09s`!).

## Dead Ends (DO NOT repeat!)
- Never run `hipBLASLt` live autotune on `key.m < 256` or `key.m > 4096`.
- Unioned LDS in FA2 regressed SWA (`0.94 -> 1.03s`).
- Micro-tweaks on single GEMV kernels (4x unroll, inblock split-K, persistent 384-block, subwarp-16) and `u32x4`/SW-pipeline NVFP4 without fusion were flat or regressed in R6.
