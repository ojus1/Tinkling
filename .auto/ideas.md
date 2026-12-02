# Optimization Ideas Backlog (Round 6 — Roofline-Prioritized)

## Completed in Rounds 1–5 (DO NOT redo!)
- [x] Split-K FlashDecoding (`122.94 -> 3.10 ms`, 88% of 960 GB/s), single-kernel WMMA MessageGate, HIP Graph 2-slot capture/replay, GPU FP64 greedy argmax, 2x-pipelined `T=1` dense GEMVs, single-barrier `W2` + LDS E2M1 LUT + dual-acc + hoisted `o_scale` (`2.28 -> 83.19 tok/s` real ckpt = `36.5x` = `447.6 GB/s`!).
- [x] Phase-split FA2 + `launch_bounds(256)` + reg `dO` + FP32 `sRS` (`64K global_bwd: 4437 -> 1740ms`, `swa_fwd: 119.5 -> 26.0ms`, `swa_bwd: 282.9 -> 103.3ms`).
- [x] `hipBLASLt` Tensile prewarm + gated `[256, 4096]` top-24 autotune (`48x Attn Linear+Ops: 6.34 -> 0.76s`, `Chunked CE-30: 1.23 -> 0.32s` @ 12K / `6.53 -> 1.76s` @ 64K!).
- [x] `vec16` NVFP4/MXFP8 dequant (`74.1 TFLOP/s` MoE @ 64K).
- **12K Train `P=3` is now `6.96 s` (`1,765 tok/s`, `2.90x` faster!) and 64K Train `P=3` is `47.75 s` (`1,373 tok/s`, `2.39x` faster!).**

## Tier 1 — Round 6 Roofline Gaps

- [ ] **`48x MoE-128 Chunk-16` Training (`3.55s = 51.0%` of 12K!) (`kernels/moe_quant.hip` + `src/rocm/hipblaslt.zig`)**
  - Over HALF of 12K training is now MoE! Check whether `hipBLASLt` autotune covers all MoE chunk GEMM shapes (including `beta == 1.0` backward GEMMs or `m < 256` per-expert shapes during training? Wait: remember NEVER autotune `m <= 128` prefill shapes, only `k >= 1152` and `m >= 160` if distinct from prefill!), and optimize `moe_scatter_add_fwd/bwd`, `moe_gather_bwd_add`, `moe_swiglu_softcap_fwd/bwd`.

- [ ] **Push Real `T=1` Decode `83.2 -> 95–120+ tok/s` (`448 -> 550+ GB/s`) (`kernels/moe_quant.hip`, `kernels/attn_ops.hip`, `src/model/inkling2.zig`)**
  - Building on `48333db` (`+14%`!): upgrade `moe_decode_w13_swiglu_t1` & `moe_decode_w2_reduce_t1` to 128-bit `u32x4` packed NVFP4 loads (32 nibbles/load) + 2-row/warp sharing `s_x`/`s_act` in registers + dual-acc MXFP8!
  - Building on `ecb4be5`: push `gemv_attn_in_t1`, `gemv_gated_wo_t1`, `gemv_lm_head_t1` (2-way Split-K or fused `lm_head + greedy_stage1` without persistent overhead) and GQA=3 grouped `flash_attn_decode_graph_t1`.

- [ ] **FlashAttention-2 Backward (`23.9%` of 12K / `37.3%` of 64K) (`kernels/flash_attn_inkling.hip`)**
  - `global_bwd = 1740 ms` at 64K is still `3.6x` slower than `global_fwd = 484 ms`. Explore `exp2f` softmax recompute, register/LDS double-buffering, and `dk_64k_48pass_ms <= 2.95 ms`.

## Dead Ends (DO NOT repeat!)
- Never run `hipBLASLt` live autotune on `key.m < 256` (stalls prefill) or `key.m > 4096` (stalls `attn_ops` single-shot GEMMs `-32%`). Keep `[256, 4096]`!
- Persistent 384-block GEMV (`-0.98%`), subwarp-16 GEMV (`-1.05%`), `atomicAddNoRet` (`-0.50%`), and log2-space `f32x4` CE (`-0.89%`) regressed.
