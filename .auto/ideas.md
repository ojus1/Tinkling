# Optimization Ideas Backlog (Roofline-Prioritized)

## Tier 1 — Massive Roofline Gaps (5×–20× Potential)

- [ ] **Selective 8-Expert Fused NVFP4/MXFP8 `T=1` Decode MoE (`src/model/inkling2.zig` + `kernels/moe_quant.hip`)**
  - Currently `runSparseMoeForward` loops over all 8 chunks of 16 experts = all 128 experts even when `T=1` only activates 8 experts, AND calls `hipStreamSynchronize` 8 times per layer (`384` host syncs/token!).
  - Replace `T == 1` path with a **single-launch fused NVFP4/MXFP8 dequant+GEMV kernel** (Lucebox/Splash style) that reads `topk_idx[0..8]` directly on GPU, streams ONLY the 8 active experts from VRAM into registers (`16×` less VRAM traffic!), fuses SwiGLU softcap `(4.0, 25.0)` + weighted scatter-add, and uses **zero** host syncs! Expected: `2.29 tok/s -> 25–60+ tok/s`.

- [ ] **Split-K FlashDecoding for 64K Global Single-Token Attention (`kernels/flash_attn_inkling.hip`)**
  - Currently `flash_attn_decode` launches only `H_q = 24` blocks on a 96-CU RX 7900 XTX (`14.4 ms` @ 64K -> `121.5 ms/tok` across 48 passes).
  - Split `kv_len` across `S` partitions (e.g. `S = 16..32`, `24 * S` blocks saturating all 96 CUs) with a tiny Wave32 LSE-combining reduction kernel. Expected: `14.4 ms -> ~1.5–2.5 ms` (`6×–10×` faster 64K decode attention).

- [ ] **Rank-64 `MessageGate` via `hipBLASLt` BF16 WMMA (`src/kernels/moe_loss.zig` + `kernels/loop_res.hip`)**
  - Currently scalar FP32 dot loops take `38.7 ms` @ 12K (`264 ms` @ 64K = `22%` of 64K P=3 training step!).
  - Fuse unweighted RMSNorm(`[h, m]`) -> BF16 `[T, 2D]`, run `hipBLASLt` WMMA GEMM `[T, 2D] x [R, 2D]^T -> [T, R]`, then fused `[T, R] x [D, R]^T` (or 2 GEMMs + fused tanh mix). Same for backward. Expected: `8×–12×` speedup on `MessageGate`.

## Tier 2 — High-Impact Fusion & Launch Overhead (1.5×–3× Potential)

- [ ] **Eliminate Per-Layer `T=1` Decode Host Overhead & Allocate Persistent Decode Scratch (`src/model/inkling2.zig`)**
  - Reuse a persistent `HybridKvCache` / decode scratch arena across `sample()` calls and fuse small helper kernels (`fp32ToBf16 + rmsNormFwd`, `addF32AndBf16ToF32`, `transposeTHtoHT`) to slash the ~1,000 kernel launches per token.
  - Explore **HIP Graphs** (`hipStreamBeginCapture` / `hipGraphLaunch`) for fixed-shape decode passes (Lucebox / AutoMegaKernel style).

- [ ] **Fused QKV+Gate+Rel+Sink Projection Packing (`src/model/inkling2.zig` + `src/rocm/hipblaslt.zig`)**
  - Currently `Attn Linear+Ops` is 30% of 12K step (`5.93 s`) running 6 separate GEMMs on `q_norm_bf16` (`wq, wk, wv, wr, gate_attn, sink_proj`).
  - On local layers where `q_norm == k_norm == v_norm`, pack weights at load time into a single fused `[Q+K+V+Gate+Rel, D]` GEMM (Splash zero-copy weight layout style) -> 1 large hipBLASLt WMMA GEMM instead of 5!

- [ ] **Vectorized 128-bit (`uint4`) NVFP4 & MXFP8 Dequant + Stream Overlap (`kernels/moe_quant.hip` + `src/model/inkling2.zig`)**
  - Vectorize `dequant_nvfp4_to_bf16` and `dequant_mxfp8_to_bf16` using 128-bit `uint4` loads/stores (currently ~185 GB/s = 19% of 960 GB/s GDDR6!).
  - Double-buffer chunk `i+1` dequant on a secondary HIP stream overlapped with chunk `i` `hipBLASLt` GEMMs (Strata expert-centric pipeline style).

- [ ] **Fused `softcapCrossEntropyFused` BF16 Gradient Output (`kernels/loss_optim.hip`)**
  - Write `dLogits` directly as BF16 inside `softcapCrossEntropyFused` instead of writing FP32 and running a separate `fp32ToBf16` kernel (eliminates ~1.2 GiB of redundant VRAM traffic per chunk!).

## Tier 3 — Deep Kernel & Inference Architecture Wins

- [ ] **Global & SWA FlashAttention-2 Backward Optimization (`kernels/flash_attn_inkling.hip`)**
  - `global_bwd_ms` is ~3.5×–4× slower than `global_fwd_ms`. Specialize `pinned_prefix_len == 0` vs `> 0` at compile time, vectorize `uint4` BF16 loads into LDS, double-buffer K/V tiles, and reduce register pressure to boost RDNA3 wave occupancy.
- [ ] **Fused `T=1` Dense GEMV Kernels (`kernels/attn_ops.hip`)**
  - For `M=1` (`T=1`), `hipBLASLt` BF16 GEMM underutilizes RX 7900 XTX bandwidth; custom Wave32 split-K BF16 GEMV for `wq/wk/wv/wo/gate/lm_head` hits 700+ GB/s.
- [ ] **Native DSpark `mtp.safetensors` 3-Layer Speculative Decoding (Lucebox / Splash / Strata)**
  - Snapshot already includes `mtp.safetensors` (`636 MB`). Wiring 4–8 token speculative drafting + batch verification into `sample()` multiplies decode throughput another `2×–3×`.
- [ ] **Exact `[1, 32]` MXFP8 Scale Indexing for Real Layers 20–23 (`kernels/moe_quant.hip`)**
  - Real `TML-d24-varloop-research` stores L20–23 scales as `[128, 2304, 72]` (`[1, 32]` block), vs `[32, 32]` in synthetic tests. Add row-wise `[1, 32]` support while keeping existing `[32, 32]` unit tests passing.
