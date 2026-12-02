# Optimization Ideas Backlog (Round 2 — Roofline-Prioritized)

## Completed in Round 1 (DO NOT redo!)
- [x] **Split-K FlashDecoding (`kernels/flash_attn_inkling.hip`)**: `122.94 ms -> 3.12 ms` (`39.4x`, Global 64K `320 us` = **87% of 960 GB/s**).
- [x] **Single-kernel RDNA3 WMMA Rank-64 MessageGate (`kernels/loop_res.hip`)**: `3.73 s -> 0.28 s` @ 12K (`13.3x`, 0 extra VRAM).
- [x] **Selective 8-Expert Fused `T=1` Decode MoE (`kernels/moe_quant.hip` + `src/model/inkling2.zig`)**: Real decode `2.28 -> 21.92 tok/s` (`9.6x`, zero host syncs).
- [x] **Exact OCP MX `[1, 32]` MXFP8 scale indexing (`kernels/moe_quant.hip` + `src/model/inkling2.zig`)** + **Guard 7 (`moe_decode_t1_all_fmts`)**.

## Tier 1 — Massive Roofline Gaps (Round 2 Top Targets)

- [ ] **Custom Wave32 BF16 `T=1` Dense GEMV Kernels (`kernels/attn_ops.hip` + `src/model/inkling2.zig`)**
  - Real `TML-d24-varloop-research` decode is still **`21.9 tok/s` (`45.6 ms/tok`, only `3.8%` of 960 GB/s GDDR6!)** because `hipBLASLt` GEMM at `M=1` (`wq, wk, wv, wr, gate_attn, sink_proj, wo`, and the giant `[201024, 2304]` `lm_head_w` = 883 MiB!) runs far below memory bandwidth!
  - Implement vectorized `u32x4` Wave32 BF16 GEMV kernels (multi-row/block or split-K for `lm_head_w`) in `kernels/attn_ops.hip` and dispatch them when `T == 1` in `src/model/inkling2.zig`.
  - Also fuse `Q + Gate + Rel + Sink` (or `Q + K + V + Gate + Rel + Sink` on local layers where `q_norm == k_norm == v_norm`) so `x[D]` is loaded into LDS ONCE!
  - Target: `21.9 tok/s -> 60–100+ tok/s`!

- [ ] **Eliminate Per-Token `T=1` Decode Launch Overhead & Persistent Decode Scratch / HIP Graphs (`src/model/inkling2.zig` + `src/rocm/hip.zig`)**
  - Currently each `T=1` token issues ~1,200 tiny kernel launches (`fp32ToBf16`, `rmsNormFwd`, `l2ClipFwd`, `sconvStaticFwd`, `gatedOutputFwd`, `addF32AndBf16ToF32`, `extractQSlice`, `memcpyAsync`).
  - Fuse adjacent `T=1` elementwise/norm ops (`fp32ToBf16 + rmsNormFwd`, `gatedOutput + wo_gemv`, `sconv + l2Clip`, `blockAttnRes` fast `T=1` path) and eliminate redundant `memcpyAsync` / host work in `sample()`.
  - Optional: add HIP Graph capture/replay bindings in `src/rocm/hip.zig` for fixed-shape decode steps.

- [ ] **FlashAttention-2 Backward Optimization (`kernels/flash_attn_inkling.hip` + `src/kernels/attn.zig`)**
  - `40x SWA-1024 FA2` (`2.86 s`, 17.4% of 12K) and `8x Global FA2` (`1.30 s` @ 12K / `39.1 s` = 43% @ 64K!) are bottlenecked by `flash_attn_bwd` (`4x` slower than `flash_attn_fwd`: `3914 ms` vs `972 ms` at 64K!).
  - Specialize `pinned_prefix_len == 0` vs `> 0` at compile time, use 128-bit `u32x4` BF16 loads into LDS, optimize WMMA `dS/dK/dV/dQ` tiling & register pressure, and reduce `atomicAdd` contention on `dQ`.

- [ ] **Vectorized 128-bit `u32x4` NVFP4/MXFP8 Dequant + MoE Gather/Scatter/SwiGLU (`kernels/moe_quant.hip` + `src/kernels/moe_loss.zig`)**
  - `48x MoE-128 Chunk-16` is `4.50 s` (`27.3%` of 12K; `35.8%` of 122 TFLOP/s).
  - Vectorize `dequant_nvfp4_to_bf16` and `dequant_mxfp8_to_bf16` (keeping exact `[1, 32]` MXFP8 scale indexing!) with 128-bit `u32x4` loads/stores (currently ~185 GB/s = 19% of 960 GB/s).
  - Vectorize `moe_gather_bf16`, `moe_scatter_add_fwd/bwd`, and `moe_swiglu_softcap_fwd/bwd` with `u32x4` / `f32x4`.

## Tier 2 — High-Impact Secondary Wins

- [ ] **Vectorized `attn_ops.hip` Training Kernels (`kernels/attn_ops.hip`)**
  - `48x Attn Linear+Ops` is **`5.99 s` (`36.3%` of 12K!)**. Vectorize `rms_norm_fwd/bwd`, `v_rms_norm_fwd/bwd`, `l2_clip_fwd/bwd`, `sconv_static_fwd/bwd`, `gated_output_fwd/bwd` using 128-bit `u32x4` loads/stores and Wave32 warp shuffles.
- [ ] **Fused `softcapCrossEntropyFused` BF16 `dLogits` + `f32x4` Vectorization (`kernels/loss_optim.hip` + `src/kernels/moe_loss.zig`)**
  - `Chunked CE-30` is `1.22 s` (`7.4%` of 12K / `6.61 s` of 64K). Vectorize row max/sum/grad passes with `f32x4` + register caching; note previous attempt failed when it regressed accuracy or overhead — measure carefully!
- [ ] **Optimize `block_attn_res_fwd/bwd` (`kernels/loop_res.hip`)**
  - Use `f32x4` vectorized loads/stores and avoid redundant norm passes.
