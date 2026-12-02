# Optimization Ideas Backlog (Round 8 — Joint E2E RL/SFT + Unit Kernel Speedups)

## Completed in Rounds 1–7 (DO NOT redo!)
- [x] Split-K FlashDecoding (`122.94 -> 3.12 ms`, 88% of 960 GB/s), single-kernel WMMA MessageGate, HIP Graph 2-slot capture/replay, GPU FP64 greedy argmax, 2x-pipelined `T=1` dense GEMVs, fused `gemv_gated_wo_t1 + sconv`, fused `block_attn_res_dual_t1`, fused `moe_router_topk_t1`, single-barrier `W2` + LDS E2M1 LUT + dual-acc + hoisted `o_scale` (`2.28 -> 81.5 tok/s` real ckpt = `35.7x`!).
- [x] Phase-split FA2 + `launch_bounds(256)` + reg `dO` + FP32 `sRS` + 128b LDS loads & V/dO prefetch (`64K global_bwd: 4437 -> 1662ms`, `64K P=3: 114.2 -> 46.40s`!).
- [x] `hipBLASLt` Tensile prewarm + gated `[256, 4096]` top-24 autotune (`48x Attn Linear+Ops: 6.34 -> 0.76s`, `Chunked CE-30: 1.23 -> 0.32s` @ 12K / `6.53 -> 1.71s` @ 64K!).
- [x] `vec16` NVFP4/MXFP8 dequant + vectorized `moe_scatter_add_bwd` + fused `moe_chunk_build_map` (`12K P=3: 20.20 -> 6.74s`, `64K P=3: 114.21 -> 46.40s`!).
- [x] Real checkpoint correctness: `uploadDeinterleavedW13`, `HybridKvCache.init` stream-0 sync, `forwardBackwardEx(..., skip_backward)`, 2 GiB checkpoint arena + `head_mark`/`step_mark`, `sampleGroup()` API wired into Tinker `/api/v1/asample`.

## Tier 1 — Round 8 SkyRL-tx Inspired E2E + Kernel Levers

- [ ] **GPU-Side Stochastic Sampling (`temperature > 0`) Inside HIP Graph (`kernels/attn_ops.hip`, `src/model/inkling2.zig`)**
  - Currently `temperature > 0` (`math_rl`, `preference/shorter`, `e2e_grpo_ms`) disables `use_gpu_greedy` and falls OFF `can_use_graph`! Every stochastic token launches ~650 un-graphed kernels + copies `804 KB` of FP32 logits D2H + runs 3 CPU loops over `201,024` floats!
  - Implement an exact GPU stochastic sampler kernel (`logitsStochasticSampleLse`) using Gumbel-Max (`arg max_v (z_v / T - log(-log(u_v)))`) or exact CDF with deterministic per-step `(seed, pos)` Philox/SplitMix64 RNG + exact FP64-accumulated LSE (`logprob = z[tok]/T - LSE(z/T)`), writing 8 bytes `(tok, logprob)` into `graph_out_pair_gpu`!
  - Pass `(pos, step_seed_lo, step_seed_hi, inv_temp_bits)` in `decode_graph_io_gpu` (just 16 bytes H2D per step!) so BOTH greedy (`T=0`) AND stochastic (`T>0`) decode execute 100% inside the captured HIP Graph!
  - Also raise `can_use_graph` limit from `pos_offset + 1 <= 512` to `kv_cache.max_seq_len` (e.g. `2048`/`4096`) so long AIME 2025 reasoning chains (650–1500+ tokens) stay at full 80+ tok/s HIP Graph speed instead of dropping off the graph at token 512!

- [ ] **Shared-Prefix KV + Batched `B=4` GRPO Rollouts in `sampleGroup()` (`src/model/inkling2.zig`, `src/model/kv_cache.zig`, `kernels/attn_ops.hip`)**
  - Currently `sampleGroup(G=4, prompt=128, gen=16)` prefills the 128-token prompt 4 separate times (`-75%` wasted prefill!) AND reads `5.38 GB` of weights 4 separate times per decode step!
  - Phase A (easy, huge win): Prefill the shared prompt ONCE into `kv_prefix`, then snapshot/copy only the `pos_offset` active KV+SConv bytes (`~16 MB` D2D = `<0.03 ms`!) before decoding each of the `G=4` sequences using the GPU-stochastic HIP Graph! Cuts prefill by `4×` immediately!
  - Phase B (even bigger SkyRL-tx win): Batched `B=4` decode (or `B=G` fused `T=B` GEMV/WMMA + shared prefix KV attention) so all `G=4` rollouts read the `5.38 GB` weights ONCE per decode step (`3×–4×` faster decode on top of `4×` faster prefill!).
  - Strict guards (`e2e_ok`): `sampleGroup(T=0, G=2)` MUST match `sample(T=0)` tokens & logprobs; `G=4` `T=0.8` rollouts MUST be diverse, finite, and deterministic for the same seed; `peak_vram_gib < 22.5 GiB`.

- [ ] **SkyRL-tx GPU-Driven Grouped / Small-Batch Direct MoE (`kernels/moe_quant.hip`, `src/kernels/moe_loss.zig`, `src/rocm/hipblaslt.zig`)**
  - `#1` training bottleneck (`48x MoE-128 = 51%` of 12K = `3.45s`) AND `#1` bottleneck in real `T=128` `e2e_fwd_only_ms`, `real_fwdbwd_ms`, and `prefill_ms`!
  - On `T=128`, average load is only `128 * 8 / 128 = 8` tokens/expert, yet we currently dequantize ALL 128 experts + stall on `8` `hipStreamSynchronize` host copies + launch `128` tiny `hipBLASLt` GEMMs per layer (`384` host syncs / `6,144` tiny GEMMs per forward!).
  - Build a direct GPU-driven small-batch (`T <= 256`) NVFP4/MXFP8 MoE kernel (zero host syncs, reads only active experts on-the-fly, skips dense dequant of empty/inactive experts!) AND eliminate per-chunk `hipStreamSynchronize` in 12K training (single async D2H of all 129 offsets once per layer instead of 8 chunk syncs!).

- [ ] **FA2 Backward + Small-`T` Occupancy + `BlockAttnRes`/`MessageGate` (`kernels/flash_attn_inkling.hip`, `kernels/loop_res.hip`, `src/kernels/attn.zig`)**
  - Fast `exp2f` (`LOG2E * score`) softmax recompute + register-cached `LSE`/`D` + ILP in `bwd_dkdv` & `bwd_dq` (avoid unioned LDS which regressed SWA!).
  - Improve `T=128` FA2 fwd/bwd and `BlockAttnRes`/`MessageGate` CU occupancy to cut `e2e_fwd_only_ms`, `real_fwdbwd_ms`, and `prefill_ms`.

## Dead Ends (DO NOT repeat!)
- Never run `hipBLASLt` live autotune on `key.m < 256` or `key.m > 4096`.
- Unioned LDS in FA2 regressed SWA (`0.94 -> 1.03s`); swizzled 32-bit LDS transpose regressed `-1.34%`; `Bc=64` LDS in `bwd_dq` regressed `-0.84%`.
- Micro-tweaks on single GEMV kernels (4x unroll, inblock split-K, persistent 384-block, subwarp-16, zero-LDS LUT, parallel-K_top W2) were flat or regressed.
