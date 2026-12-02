# Optimization Ideas Backlog (Round 4 — Roofline-Prioritized)

## Completed in Rounds 1–3 (DO NOT redo!)
- [x] Split-K FlashDecoding (`122.94 -> 3.23 ms`, ~85% of 960 GB/s).
- [x] Single-kernel RDNA3 WMMA Rank-64 MessageGate + multi-block `T=1` MessageGate.
- [x] Selective 8-expert `T=1` decode MoE + Wave32 BF16 `T=1` GEMVs + GPU FP64 greedy argmax + HIP Graph 2-slot capture/replay (`2.28 -> 69.72 tok/s` real checkpoint = `30.6x`!).
- [x] Phase-split Global/SWA FA2 + spill-free `bwd_dq` (`64K swa_fwd: 119.5 -> 25.3ms`, `global_fwd: 976 -> 474ms (55.7 TF)`, `global_bwd: 4437 -> 2188ms`; `12K SWA: 2.87 -> 1.00s`, `Global: 1.31 -> 0.74s`).
- [x] `hipBLASLt` Tensile prewarm + vectorized `attn_ops.hip` (`48x Attn Linear+Ops: 6.34 -> 0.76s` @ 12K; `167 -> 82ms` @ 64K!).
- [x] `vec16` NVFP4/MXFP8 dequant (`3.77x`/`2.54x` faster) + `vec8` MoE gather/scatter/SwiGLU (`64K MoE = 73.1 TFLOP/s`).
- **Full 64K Train `P=3` is now `56.81 s` (down from `114.21 s` = `2.01x`!) and 12K Train `P=3` is `8.03 s` (`1,531 tok/s`, down from `20.20 s` = `2.52x`!).**

## Tier 1 — Round 4 Massive Roofline Gaps

- [ ] **Multi-Row 128-bit `T=1` Decode MoE (`kernels/moe_quant.hip`) — BIGGEST REAL DECODE TARGET**
  - Real `T=1` decode is `69.72 tok/s` (`14.34 ms/tok`), with HIP Graph already active, so `14.34 ms/tok` is pure GPU kernel time (~360 GB/s actual weight BW vs 960 GB/s GDDR6!).
  - `moe_decode_w13_swiglu_t1` currently computes only **1 row per warp** (re-reading `s_x` for every single output row!). Upgrade to **4 rows/warp** (or 2 gate + 2 up rows/warp) with `u32x4` loads so `xlo/xhi` stay in registers across 4 rows!
  - `moe_decode_w2_reduce_t1` currently loops sequentially over `K_top=8` with **16 `__syncthreads()` barriers** and 1 row/warp! Upgrade to multi-row/warp (4 rows/warp) or preload all `K_top` activations / split-K reduction!

- [ ] **Fused `gemv_lm_head_t1 + logits_greedy_stage1` & Higher-BW `T=1` Dense GEMVs (`kernels/attn_ops.hip` + `src/model/inkling2.zig`)**
  - `[201024, 2304]` BF16 LM head is **926 MB** (minimum ~1.0 ms at 960 GB/s). Fusing greedy stage-1 max+FP64-sum_exp directly into `gemv_lm_head_t1` eliminates writing & reading 804 KB FP32 logits!
  - Tune `gemv_attn_in_t1` and `gemv_gated_wo_t1` for >700 GB/s GDDR6 (wider K-unroll, split-K on small-N `wk`/`wv`/`wr`/`sink_proj`, verify HIP Graph replays on every decode token `gen=1..16` with zero re-captures!).

- [ ] **Chunked Softcap-30 Cross-Entropy (`kernels/loss_optim.hip` + `src/kernels/moe_loss.zig`) — #2 Training Bottleneck (`15.3%` of 12K / `6.53s` of 64K!)**
  - Still completely untouched at `1.23 s` @ 12K (`6.53 s` @ 64K)!
  - Vectorize `softcapCrossEntropyFused` with `f32x4` loads/stores + fast `exp2f` + register-friendly single-warp/block reduction, and fuse BF16 `dLogits` output if possible (or optimize the `fp32ToBf16` + CE pipeline).

- [ ] **`48x MoE-128 Chunk-16` Training (`3.61 s` = `44.9%` of 12K!) (`kernels/moe_quant.hip` + `src/kernels/moe_loss.zig`)**
  - Optimize `moe_scatter_add_fwd/bwd` and `moe_gather_bwd_add` (vectorized `u32x4`/`f32x4`, reduce `atomicAdd` contention or improve coalescing).

- [ ] **FlashAttention-2 Backward (`kernels/flash_attn_inkling.hip`) — Still `37.5%` of 64K (`global_bwd = 2188 ms` vs `474 ms` fwd!)**
  - Attack `bwd_dkdv` and `bwd_dq` (`4.6x` slower than fwd): fast `exp2f` softmax recompute, WMMA tile/register tuning, and push `dk_64k_48pass_ms` from `3.23 ms -> <= 2.90 ms`.

## Dead Ends (DO NOT repeat!)
- Never run live multi-algo `hipBLASLt` micro-benchmarking on the first call to `gemmRowMajor` (`m <= 4096`): it stalls `prefill` (`s_pf`) and triggers the timing sanity guard! Keep `prewarmTensileFamilies()` in `HipBlasLt.init()` only.
