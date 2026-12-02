# Optimization Ideas Backlog (Round 3 — Roofline-Prioritized)

## Completed in Rounds 1 & 2 (DO NOT redo!)
- [x] Split-K FlashDecoding (`122.94 -> 3.12-3.65 ms`, ~85% of 960 GB/s).
- [x] Single-kernel RDNA3 WMMA Rank-64 MessageGate (`3.73 -> 0.28 s` @ 12K) + multi-block `T=1` MessageGate.
- [x] Selective 8-expert `T=1` decode MoE + 4-row Wave32 BF16 `T=1` GEMVs (`gemv_attn_in_t1`, `gemv_gated_wo_t1`, `gemv_lm_head_t1`) + GPU FP64 greedy argmax + fused `BlockAttnRes`-RMSNorm + in-place SConv (`2.28 -> 68.19 tok/s` real checkpoint = `29.9x`!).
- [x] LDS-tiled `sRP` + reg `rel_states` FA2 (`40x SWA-1024: 2.87 -> 1.85 s`).
- [x] Vectorized `vec16` NVFP4/MXFP8 dequant (`3.77x`/`2.54x` faster!) + `vec8` MoE gather/scatter/SwiGLU (`48x MoE-128: 4.50 -> 3.65 s`, `72.5 TFLOP/s` at 64K).

## Tier 1 — Round 3 Massive Roofline Gaps

- [ ] **Diagnose & Fix `48x Attn Linear+Ops` (`6.34 s` = `42.7%` of 12K train!) in `src/rocm/hipblaslt.zig` & `kernels/attn_ops.hip`**
  - Critical clue: `attn_ops_ms` takes `132 ms` at `T=12,288` vs only `167 ms` at `T=65,536` (`5.33x` more tokens, only `1.26x` slower!).
  - Likely culprit: `hipBLASLt` heuristic #0 (`results[0].algo`) picks a terrible slow kernel for `M=12288` (or `N=24` `sink_proj`, or `beta=1.0` backward GEMMs), OR one of the `attn_ops.hip` training kernels (`rmsNorm`, `l2Clip`, `sconvStatic`, `gatedOutput`) has low occupancy / scalar loads!
  - In `src/rocm/hipblaslt.zig`: request up to 16 heuristics and micro-benchmark/select the fastest verified algorithm per `PlanKey` (cached once per shape, zero steady-state overhead!).
  - In `kernels/attn_ops.hip`: vectorize `rms_norm_fwd/bwd`, `v_rms_norm_fwd/bwd`, `l2_clip_fwd/bwd`, `sconv_static_fwd/bwd`, `gated_output_fwd/bwd` with 128-bit `u32x4` loads/stores!

- [ ] **Push Real Decode `68.2 -> 100-150+ tok/s` via HIP Graphs + Faster `T=1` GEMVs (`src/rocm/hip.zig`, `src/model/inkling2.zig`, `kernels/attn_ops.hip`)**
  - Currently `14.66 ms/tok` (`113.2 GB/s = 11.8%` of 960 GB/s).
  - Add HIP Graph bindings (`hipStreamBeginCapture`, `hipStreamEndCapture`, `hipGraphInstantiate`, `hipGraphLaunch`, `hipGraphExecDestroy`, `hipGraphDestroy`) in `src/rocm/hip.zig` and capture/replay `T=1` decode steps (using GPU-side `pos_offset` / `kv_len` or graph-node update) to eliminate ~500 host kernel launches per token!
  - Optimize `gemv_lm_head_t1` (`[201024, 2304]` = 926 MB), `gemv_attn_in_t1`, and `gemv_gated_wo_t1`: wider K-unroll, split-K or 2-warp/row, fused `gemv_lm_head_t1 + logits_greedy_stage1` (avoid writing & re-reading 804 KB of FP32 logits in VRAM when greedy!).
  - Optimize `moe_decode_w13_swiglu_t1` & `moe_decode_w2_reduce_t1` in `kernels/moe_quant.hip` (2-4 rows/warp so `s_x`/`s_act` reads amortize across rows, boosting `T=1` MoE bandwidth!).

- [ ] **FlashAttention-2 Backward (`kernels/flash_attn_inkling.hip`) + Fix 64K `global_bwd` Regression**
  - In `fa71734`, LDS-tiled `sRP` cut SWA `-35%`, but raised 64K `global_bwd` from `3914 -> 4437 ms` because `sRP` runs on all 64K tiles even when `q_row - k_col >= rel_extent` (98% of tiles!). Gate `sRP` strictly to tiles intersecting `dist < rel_extent`!
  - Specialize `pinned_prefix_len == 0` vs `> 0` at compile time, reduce `dQ` `atomicAdd` contention (or dedicated non-atomic `dQ` kernel), and recover `dk_64k_48pass_ms` from `3.65 ms` back to `<= 3.10 ms`.

- [ ] **Chunked Softcap-30 Cross-Entropy (`kernels/loss_optim.hip` + `src/kernels/moe_loss.zig`)**
  - `1.22 s` (`8.2%` of 12K / `6.54 s` of 64K). Note `loss_optim.hip` still hasn't been beaten yet — focus on fusing BF16 `dLogits` write directly (skipping the separate `fp32ToBf16` pass on `[1024, 201024]`!) or vectorized `f32x4` two-pass softmax+grad with careful VGPR budget.
