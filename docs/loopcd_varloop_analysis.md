# Technical Analysis & Engineering Specification: `TML-d24-varloop-research` vs `Inkling-2-Mini` and `LoopCD` Integration

**Target Engine:** `inkling-tinker-zig` (AMD RX 7900 XTX `gfx1100` 23.98 GiB VRAM + 62 GiB DDR4 Host RAM + Intel UHD 630 iGPU, Zig 0.17.1, ROCm 10.2)  
**Primary Consumers:** `@model-hetero` (`src/model/{config,kv_cache,inkling2}.zig`), `@tinker-server` (`src/server/tinker_types.zig`, `src/main.zig`), `@verifier` (`tests/bench_64k.zig`)  
**Primary Sources Verified:**
- HuggingFace checkpoints (`config.json`, `hf_quant_config.json`, `README.md`, `model.safetensors.index.json`, and HTTP Range-fetched safetensors headers) for `thinkingmachines/Inkling-2-Mini` and `thinkingmachines/TML-d24-varloop-research`
- `docs/reference_modeling_inkling2_loop.py` (HuggingFace `transformers` `Inkling2Loop`), plus upstream `vLLM #69028`, `SGLang #51926` (`configs/inkling2.py`, `models/inkling2.py`, `models/inkling_common/inkling2_{loop,attn,attn_res}.py`), and `llama.cpp #32768`
- **LoopCD (Apple):** Liu et al., *"Decoding Looped Transformers Better for (Almost) Free"*, `arXiv:2610.02185`
- **LoopCD (POSTECH):** Yu, So & Park, *"LoopCD: Loop-wise Contrastive Decoding for Improving Reasoning in Looped Language Models"*, `arXiv:2609.24196`

---

## Executive Summary

1. **Zero Weight / Schema Divergence Between `Inkling-2-Mini` and `TML-d24-varloop-research`:**
   - HTTP Range inspection of both safetensors headers confirms **byte-for-byte identical** file sizes (`19,526,019,168 B = 18.1850 GiB`, `1,244` tensors in `model-00001-of-00001.safetensors`; `635,801,416 B = 0.5921 GiB`, `54` tensors in `mtp.safetensors`), **zero** tensor-name, shape, or dtype differences, and **identical** `hf_quant_config.json` (`67,924 B`).
   - **Important misconception corrected:** `TML-d24-varloop-research` does **not** add an Adaptive Computation Time (ACT) halting head or extra router weights. `loop_config.is_varloop = true` is a **training/capability flag** indicating midtraining over `P ∈ {1, 2, 3, 4, 5}` passes (ratio `1:2:6:2:1`, post-trained at `P = 3`), unlocking two runtime capabilities forbidden on fixed-loop `Inkling-2-Mini`: (a) variable `loop_num_passes ∈ {1..5}`, and (b) optional cross-pass shared KV caching (`loop_share_cache = true`).
   - **Reference-code gap noted:** `docs/reference_modeling_inkling2_loop.py` (HF `transformers`) does **not** implement `is_varloop` validation or `loop_share_cache` aliasing (it always allocates per-visit KV caches). Exact `is_varloop` and `loop_share_cache` semantics come from the official SGLang (`#51926`) and vLLM (`#69028`) implementations documented in Section 2.
2. **64K Memory & Compute Impact:**
   - Text-only GPU-resident quantized weights are **16.7294 GiB** (`17,963,039,904 B`, excluding `883.41 MiB` CPU-resident `embed.weight` and `607.03 MiB` `visual.*`).
   - At `T = 65,536` (64K), `loop_share_cache = true` freezes BF16 KV cache at **`1.0781 GiB`** (`4` global + `20` SWA streams) across **all** `P ∈ {1..5}`, cutting 64K KV VRAM by **50.0% at `P=3`** (`2.1562 → 1.0781 GiB`) and **66.7% at `P=5`** (`3.2344 → 1.0781 GiB`), while keeping all `24 + 12(P-1)` short-convolution (`sconv`) recurrent states per-visit (`1.83–5.48 MiB` FP32).
   - 64K soft-prompt training (`forward_backward`) never uses `loop_share_cache`; activation checkpointing in Tier-1 pinned DDR4 RAM scales linearly from **`6.75 GiB` (`P=1`)** to **`14.06 GiB` (`P=3`)** to **`21.38 GiB` (`P=5`)** — fitting comfortably inside our 62 GiB host RAM for every `P ∈ {1..5}` while keeping peak RX 7900 XTX VRAM `< 22.5 GiB`.
3. **LoopCD Architectural Verdict for `asample()` & GRPO/ELM Rollouts:**
   - **Cutting `P=3 → P=2` for faster rollouts:** Only **`LoopCD-Hidden`** delivers a real speedup — saving **`22.9%` linear FLOPs / `23.8%` 64K-decode FLOPs** (not `33%`, because the 6-layer prelude, 6-layer coda, and 200K LM head are fixed overhead) with **zero** extra coda/LM-head pass and **zero** read-only coda KV complexity. By contrast, **`LoopCD-Logits` at `P=2`** pays a second 6-layer coda + 200K LM-head pass (`+20.6%` of a `P=3` pass), reducing total savings to only **`2.3%`** (`0.977×` of unguided `P=3`).
   - **Boosting rollout quality for GRPO/TTRL majority voting:** At full depth (`P=3` on both models, or `P=4/5` on `varloop`), **`LoopCD-Hidden`** (`+0%` FLOPs) and **`LoopCD-Logits` with Adaptive Margin Gating + APC** (`+20.6%` FLOPs at `P=3`) resolve hard reasoning tokens (numbers, operators, step transitions), raising `pass@1` and `pass@k`. In Tinker RL, `asample()` must emit the **guided** `log π_LoopCD(y_t)` as behavior logprobs so `forward_backward()` PPO/CISPO/DR-GRPO importance ratios `ρ_t = exp(log π_θ - log π_LoopCD)` remain mathematically unbiased.
   - **Crucial Inkling-2-specific detail for `LoopCD-Hidden`:** Because Inkling-2 uses Block AttnRes (`Inkling2AttnResState`), the loop output entering Coda Layer 18 consists of **two** loop-dependent tensors `(B_2^{(p)}, partial^{(p)})` (the Layer 12 block boundary and Layer 17 output). `LoopCD-Hidden` should extrapolate **both** tensors before entering Layer 18 (`9.0 KiB` state for single-token decode).

---

## 1. Byte-Exact Checkpoint & Configuration Comparison: `Inkling-2-Mini` vs `TML-d24-varloop-research`

### 1.1 `config.json` & `hf_quant_config.json` Diff

A direct diff of the live HuggingFace repositories reveals only **three** lines changed in `config.json` and **zero** bytes changed in `hf_quant_config.json` or `model.safetensors.index.json`:

| File / Field | `thinkingmachines/Inkling-2-Mini` | `thinkingmachines/TML-d24-varloop-research` | Impact on Zig Engine |
|---|---|---|---|
| Top-level `dtype` | `"bfloat16"` | *(omitted; uses `text_config.torch_dtype = "bfloat16"`)* | Parser must fallback to `text_config.torch_dtype` |
| `text_config.loop_config.core_start` | `6` | `6` | Identical 12-layer loop core `[6, 18)` |
| `text_config.loop_config.core_end` | `18` | `18` | Identical |
| `text_config.loop_config.num_passes` | `3` (fixed) | `3` (default; overridable `1..5`) | Unlock override only when `is_varloop == true` |
| `text_config.loop_config.gate_rank` | `64` | `64` | Identical rank-64 message controllers |
| **`text_config.loop_config.is_varloop`** | **`false`** | **`true`** | Gates `num_passes` override & `loop_share_cache` |
| `text_config.tool_call_author_name_mode` | *(default `"tool_name"`)* | `"independent"` | Chat/tool renderer metadata only |
| `hf_quant_config.json` | `67,924 B` | `67,924 B` (**byte-identical**) | Identical NVFP4 / MXFP8 / BF16 / FP32 groups |
| `model.safetensors.index.json` | `109,300 B` | `109,300 B` (**byte-identical**) | Identical single-shard map |

### 1.2 Byte-Exact Safetensors Header Inspection (HTTP Range Verified)

Both repositories serve identical binary layouts:
- **`model-00001-of-00001.safetensors`:** `19,526,019,168 bytes` (`18.1850 GiB`), JSON header `148,408 bytes` (+ 8-byte length prefix), `1,244` tensors, `__metadata__: {"format": "pt"}`.
- **`mtp.safetensors` (DSpark 3-layer draft head):** `635,801,416 bytes` (`0.5921 GiB`), JSON header `5,664 bytes`, `54` BF16 tensors (not required for text training/basic sampling).
- **Header comparison (`Inkling-2-Mini` vs `TML-d24-varloop-research`):** `0` missing keys, `0` extra keys, `0` shape or dtype mismatches.

#### Exact Byte Breakdown of `model-00001-of-00001.safetensors`

| Weight Group | Storage Dtype(s) | Placement in Zig Engine | Exact Bytes | MiB | GiB |
|---|---|---|---:|---:|---:|
| MoE Experts L0–L19 (`w13`, `w2` NVFP4 E2M1 `[1,16]`) | `U8` (2×4-bit packed) | **GPU VRAM** | `10,192,158,720` | `9,720.00` | `9.4922` |
| MoE Experts L0–L19 NVFP4 block scales | `F8_E4M3` | **GPU VRAM** | `1,274,019,840` | `1,215.00` | `1.1865` |
| MoE Experts L0–L19 NVFP4 `amax` + `outer_scale_denom` | `F32` | **GPU VRAM** | `20,640` | `0.02` | `0.0000` |
| MoE Experts L20–L23 (`w13`, `w2` MXFP8 E4M3 `[32,32]`) | `F8_E4M3` | **GPU VRAM** | `4,076,863,488` | `3,888.00` | `3.7969` |
| MoE Experts L20–L23 MXFP8 block scales (`ue8m0`) | `U8` | **GPU VRAM** | `127,401,984` | `121.50` | `0.1187` |
| Attention projections (`wq/wk/wv/wr/gate/wo/sink/sconv/clip`) | `BF16` | **GPU VRAM** | `1,293,355,008` | `1,233.44` | `1.2045` |
| LM Head (`model.llm.unembed.weight` `[201024, 2304]`) | `BF16` (FP32 fwd out) | **GPU VRAM** | `926,318,592` | `883.41` | `0.8627` |
| Loop Controllers L6–L17 (`{attn,k,v,mlp}.{down,gain,forget}`) | `BF16` | **GPU VRAM** | `56,623,104` | `54.00` | `0.0527` |
| MoE Router (`mlp.gate.weight` BF16 + `bias` FP32) | `BF16` + `F32` | **GPU VRAM** | `14,168,064` | `13.51` | `0.0132` |
| Layer/Embed/Final RMSNorms + `attn/mlp_sconv` | `BF16` | **GPU VRAM** | `1,152,000` | `1.10` | `0.0011` |
| Block AttnRes + Cross-Pass Message Queries | `F32` | **GPU VRAM** | `958,464` | `0.91` | `0.0009` |
| **Subtotal: Text-Only GPU-Resident Weights** | Mixed | **RX 7900 XTX VRAM** | **`17,963,039,904`** | **`17,130.89`** | **`16.7294`** |
| Token Embeddings (`model.llm.embed.weight` `[201024, 2304]`) | `BF16` | **CPU RAM (AVX2 gather)** | `926,318,592` | `883.41` | `0.8627` |
| Vision Tower (`model.visual.*`, 23 ViT layers) | `BF16` | **Skipped (text-only) / CPU** | `636,512,256` | `607.03` | `0.5928` |
| **Total Tensor Payload** | All | Disk (`mmap`) | **`19,525,870,752`** | **`18,621.33`** | **`18.1849`** |

**Exact Tensor Shapes Critical for `safetensors.zig` (Verified from Header):**
- **NVFP4 Experts (Layers `0..19`):**
  - `w13_weight`: `U8 [128, 2304, 1152]` (two 4-bit values packed per byte along the `2304` input dim -> `1152` packed bytes; `2304 = 2 * 1152` interleaved `gate`/`up` rows), `w13_weight_scale`: `F8_E4M3 [128, 2304, 144]` (`144 = 2304 / 16`), `w13_weight_amax`: `F32 [128]`, `w13_weight_outer_scale_denominator`: `F32 [1]`.
  - `w2_weight`: `U8 [128, 2304, 576]` (`576 = 1152 / 2` packed bytes), `w2_weight_scale`: `F8_E4M3 [128, 2304, 72]` (`72 = 1152 / 16`), `w2_weight_amax`: `F32 [128]`, `w2_weight_outer_scale_denominator`: `F32 [1]`.
- **MXFP8 Experts (Layers `20..23`):**
  - `w13_weight`: `F8_E4M3 [128, 2304, 2304]`, `w13_weight_scale`: `U8 [128, 2304, 72]` (`ue8m0`, `72 = 2304 / 32`, note: `hf_quant_config.json` lists `weight_block_shape: [32, 32]` during quant, stored per-row-per-32-col in checkpoint as `[128, 2304, 72]`).
  - `w2_weight`: `F8_E4M3 [128, 2304, 1152]`, `w2_weight_scale`: `U8 [128, 2304, 36]` (`ue8m0`, `36 = 1152 / 32`).
- **Block AttnRes & Cross-Pass Queries (All `F32`):**
  - `model.llm.attn_res.attn_queries.{0..22}` -> decoder layers `l = 1..23` (`idx = l - 1`). Indices `4, 10, 16, 22` (global layers `5, 11, 17, 23`) have shape **`[3, 2304]`** for separate `(Q, K, V)` input mixtures; all other indices have shape **`[2304]`**.
  - `model.llm.attn_res.mlp_queries.{0..23}` -> `[2304]` for layers `0..23`.
  - `model.llm.attn_res.output_query` -> `[2304]`.
  - `model.llm.middle_cycle_cross_pass_queries` (`[24, 2304]`) and `model.llm.middle_cycle_cross_pass_kv_queries` (`[24, 2304]`): **EXACT interleaving for core layer `c = l - 6 ∈ {0..11}`** (verified in `sglang/srt/models/inkling_common/inkling2_loop.py:38-43`):
    - `Q_attn[c] = middle_cycle_cross_pass_queries[2*c]`
    - `Q_k[c]    = middle_cycle_cross_pass_kv_queries[2*c]`
    - `Q_v[c]    = middle_cycle_cross_pass_kv_queries[2*c + 1]`
    - `Q_mlp[c]  = middle_cycle_cross_pass_queries[2*c + 1]`
- **Loop Message Controllers (Layers `6..17`, All `BF16`):**
  - `model.llm.layers.{6..17}.controllers.{attn,k,v,mlp}.down_weight`: `[64, 4608]`
  - `model.llm.layers.{6..17}.controllers.{attn,k,v,mlp}.gain_weight`: `[2304, 64]`
  - `model.llm.layers.{6..17}.controllers.{attn,k,v,mlp}.forget_weight`: `[2304, 64]`

---

## 2. Exact Mathematical Comparison: `is_varloop = false` vs `is_varloop = true`

### 2.1 Shared Forward Architecture (Prelude → Loop Core → Coda)

Let $L = 24$ physical layers, $D = 2304$, block size $B = 6$, prelude $[0, 6)$, loop core $[6, 18)$ ($12$ layers), coda $[18, 24)$, and global full-attention layers $\mathcal{G} = \{5, 11, 17, 23\}$ (all other 20 layers are SWA with window $W = 1024$). Let $P = \texttt{loop\_num\_passes}$ be the active pass count. Total logical layer visits are:
$$N_{\mathrm{visits}}(P) = 24 + 12(P - 1) \in \{24, 36, 48, 60, 72\} \quad \text{for } P \in \{1, 2, 3, 4, 5\}.$$

1. **Block AttnRes State (`Inkling2AttnResState`):**
   - Maintained as `(blocks, partial)` where `blocks` starts empty `[]` and `partial = embed_norm(embed(x))`.
   - Before layer $l > 0$, attention inputs are mixed via scaled dot-product attention over $\text{RMSNorm}_0(\text{stack}(\text{blocks}, \text{partial}))$ with FP32 query $q^{\mathrm{attn}}_{l-1} / \sqrt{D}$ (1 query for SWA layers; 3 queries for `(Q, K, V)` on global layers $l \in \mathcal{G}$).
   - At block boundaries $l \in \{0, 6, 12, 18\}$ (`l % 6 == 0`), the pre-layer `partial` is appended to `blocks`, and the post-attention residual resets to `attn_out` (instead of `partial + attn_out`).
   - Thus, after Prelude layers `0..5`:
     - `prelude_blocks` has **1** tensor: $[B_0 = \text{embed\_norm}(x)]$.
     - `prelude_partial` is the Layer 5 output ($h_{\mathrm{pre}}$).
2. **Pass Reset & Cross-Pass Message Bank (Passes $p = 0, 1, \dots, P-1$):**
   - **Pass $p = 0$:** Runs core layers `6..17` starting from `(prelude_partial, prelude_blocks)` with `messages = None` (controllers **not** invoked!). At layer `6`, `prelude_partial` is appended as $B_1$; at layer `12`, Layer 11's output is appended as $B_2^{(0)}$; after layer `17`, `partial` is $h^{(0)}$.
   - **Passes $p \in \{1, \dots, P-1\}$:**
     - **Message Bank Extraction:** Slices `blocks[len(prelude_blocks)+1:]` (skipping $B_0$ and $B_1$, leaving **only** $B_2^{(p-1)}$ from Layer 11!) and concatenates $h^{(p-1)}$ from Layer 17:
       $$\mathcal{M}^{(p-1)} = \big[B_2^{(p-1)},\; h^{(p-1)}\big] \in \mathbb{R}^{B \times T \times 2 \times D}.$$
     - **State Reset:** Resets `(partial, blocks) ← (prelude_partial, prelude_blocks)`! Every pass restarts from the exact same prelude output and only sees the previous pass through $\mathcal{M}^{(p-1)}$.
     - **Message Retrieval & Rank-64 Controller Mixing:** For each core layer $c = l - 6 \in \{0..11\}$ and stream $s \in \{\text{attn/q}, \text{k}, \text{v}, \text{mlp}\}$:
       $$m_{c,s} = \mathrm{AttnRes}\!\big(\mathcal{M}^{(p-1)},\; Q_{c,s}/\sqrt{D},\; \text{normalize\_values=true}\big)$$
       $$u_{c,s} = \mathrm{BF16}\!\big([\mathrm{RMSNorm}_0(d_{c,s}) \;\|\; \mathrm{RMSNorm}_0(m_{c,s})]\big), \qquad r_{c,s} = \mathrm{BF16}(u_{c,s} W^{\mathrm{down}\top}_{c,s}) \in \mathbb{R}^{64}$$
       $$\tilde{d}_{c,s} = \big(1 - \tanh(r_{c,s} W^{\mathrm{forget}\top}_{c,s})\big) \odot d_{c,s} + \tanh(r_{c,s} W^{\mathrm{gain}\top}_{c,s}) \odot m_{c,s} \quad (\text{FP32}).$$
       *(Note: on SWA core layers, `attn_res` produces a single destination stream $d$, which splits into 3 streams `(d, d, d)` when mixed with `attn`, `k`, `v` controllers!)*
3. **Coda (`18..23`) & Final Output:**
   - Enters Layer 18 with `blocks` $= [B_0, B_1, B_2^{(P-1)}]$ and `partial` $= h^{(P-1)}$. Layer 18 appends $B_3^{(P-1)} = h^{(P-1)}$.
   - After Layer 23, `final_input` attends over 5 states $[B_0, B_1, B_2^{(P-1)}, B_3^{(P-1)}, h_{\mathrm{coda}}]$, followed by `norm`, FP32 `lm_head`, and `softcap(z) = 30.0 * tanh(z / 30.0)`.

### 2.2 Every Exact Mathematical & Systems Difference (`is_varloop = false` vs `true`)

| Dimension | `Inkling-2-Mini` (`is_varloop = false`) | `TML-d24-varloop-research` (`is_varloop = true`) |
|---|---|---|
| **Allowed `loop_num_passes` ($P$)** | Locked to $P = 3$ (config validator enforces $P \ge 2$; vLLM/SGLang reject any override) | Dynamic $P \in \{1, 2, 3, 4, 5\}$ (config validator enforces $P \ge 1$) |
| **At $P = 1$ (Single-Pass Mode)** | Disallowed (OOD; Coda trained only on 3-pass distributions) | **Valid.** Loop `range(1, P)` is empty -> `controllers.*` and `middle_cycle_cross_pass_*_queries` have **0 executions**! Becomes a pure 24-layer MoE. |
| **At $P \in \{2, 4, 5\}$** | Disallowed (OOD) | **Valid.** Midtrained on `1:2:6:2:1` pass distribution; post-trained at `P=3`. |
| **KV Cache Mapping (`cache_layer_id(l, p)`)** | Always **per-visit** (`loop_share_cache = false`): `48` KV streams (`8` global + `40` SWA). Mapping: `l` for `p=0`, `24 + (p-1)*12 + (l-6)` for `p >= 1`. | **Selectable:**<br>• `loop_share_cache = false` (default): `24 + 12(P-1)` KV streams (`2+2P` global + `10+10P` SWA).<br>• **`loop_share_cache = true`**: `cache_layer_id(l, p) = l` (**constant 24 KV streams**: `4` global + `20` SWA regardless of $P$!). |
| **Short-Conv State Mapping (`conv_layer_id(l, p)`)** | Always **per-visit**: `48` × 4 conv states (`3.66 MiB` FP32). | Always **per-visit** even when `loop_share_cache = true`! `24 + 12(P-1)` × 4 conv states (`1.83–5.48 MiB` FP32). |
| **Cross-Pass KV Attention Semantics (Inference)** | Strictly **intra-pass KV isolation**: during pass `p`, token `t` attends ONLY to pass `p`'s cached $(K_{0..t-1}^{(p)}, V_{0..t-1}^{(p)})$! | Under `loop_share_cache = false`: identical intra-pass isolation.<br>Under **`loop_share_cache = true`**: **cross-pass overwrite semantics**:<br>1. Single-token decode at step `t`: pass `p=0` attends to **pass `P-1`'s** cached KV at `0..t-1` plus its own `(K_t^{(0)}, V_t^{(0)})`, writing slot `t`. Each pass `p` overwrites slot `t`, leaving `(K_t^{(P-1)}, V_t^{(P-1)})` for future tokens `> t`.<br>2. Chunked prefill `[a..b)`: pass `p` overwrites all `[a..b)` simultaneously, so in-chunk tokens attend to pass `p` while prior-chunk tokens `[0..a)` reflect pass `P-1`. |
| **Training (`forward_backward`) Semantics** | Full-sequence FlashAttention-2 per visit (`48` visits). No persistent KV cache. | Full-sequence FlashAttention-2 per visit (`24 + 12(P-1)` visits). **`loop_share_cache` MUST be ignored/disabled during training** because autograd cannot overwrite prior-pass K/V in place. |
| **MTP / DSpark Speculative Drafting** | `target_layer_ids = [5, 23, 41, 48]` valid at `P = 3`. | `target_layer_ids` depends on `num_layer_visits = 48`; vLLM/SGLang disable DSpark if `P != 3`. |
| **`docs/reference_modeling_inkling2_loop.py`** | Exact match (`lines 1397-1468`). | Does **not** check `is_varloop` or implement `loop_share_cache`; engine must follow SGLang `configs/inkling2.py:118-216` rules. |

### 2.3 Empirical Pass-Scaling Profile (`TML-d24-varloop-research` Official Benchmarks)

Selected scores from Thinking Machines' `README.md` showing where `P=2` already recovers most of `P=3` and where `P=4/5` surpasses `P=3` (notably **massive long-context MRCR gains** on `varloop`!):

| Benchmark | Inkling-2-Mini (`P=3`) | Varloop `P=1` | Varloop `P=2` | Varloop `P=3` | Varloop `P=4` | Varloop `P=5` |
|---|---:|---:|---:|---:|---:|---:|
| SWEBench Verified (bash) | `79.2%` | `56.3%` | **`76.5%`** | `78.7%` | `79.3%` | **`79.6%`** |
| SWEBench Pro v2 (Hard) | `77.9%` | `39.7%` | `69.1%` | **`78.9%`** | `76.0%` | `78.4%` |
| DeepSWE v1.1 | `48.2%` | `0.7%` | `28.3%` | `47.4%` | `46.9%` | `48.2%` |
| GPQA Diamond | `86.6%` | `69.6%` | `79.2%` | **`84.2%`** | `81.9%` | `83.1%` |
| LongBench v2 | `66.9%` | `50.6%` | `61.8%` | `66.5%` | `66.2%` | `66.4%` |
| GraphWalks BFS (1M) | `50.0%` | `5.7%` | `39.4%` | `52.1%` | `56.2%` | **`57.8%`** |
| **MRCR v2 (8-needle, 256K–512K)** | `46.4%` | `26.2%` | `65.2%` | **`89.2%`** | **`93.4%`** | `92.1%` |
| **MRCR v2 (8-needle, 512K–1M)** | `37.7%` | `20.6%` | `49.7%` | **`72.3%`** | **`81.4%`** | `79.9%` |
| AA-Omniscience non-hallucination | `64.6%` | `79.3%` | `85.0%` | `84.0%` | `85.7%` | **`85.9%`** |
| Destructive actions (↓ better) | `10.2%` | `26.6%` | `16.4%` | `7.8%` | **`3.1%`** | `7.0%` |

*(Plus SGLang PR #51926 & llama.cpp #32768 report that `loop_share_cache = true` on `TML-d24-varloop-research` actually **improved** GSM8K slightly from `88.5% → 90.0%`!)*

---

## 3. Exact 64K VRAM, KV Cache, FLOPs, and Soft-Prompt Reach Analysis (`P = 1..5`)

### 3.1 64K (`T = 65,536`) KV Cache & Short-Conv State Sizes

Per token per KV stream: $2 \times H_{\mathrm{kv}} \times d_{\mathrm{head}} = 2 \times 8 \times 128 = 2048$ elements (`4,096 B` in BF16, `2,048 B` in FP8). Each SWA stream holds $W = 1024$ tokens (`4.00 MiB` BF16 / `2.00 MiB` FP8). Each visit's 4 SConv states (`k_sconv` 1024, `v_sconv` 1024, `attn_sconv` 2304, `mlp_sconv` 2304; `state_len = 3`) take `79,872 B` (`78 KiB`) in FP32.

| Passes $P$ | Visits | `loop_share_cache = false` (Per-Visit KV) | BF16 KV @ 64K | FP8 KV @ 64K | `loop_share_cache = true` (Shared KV) | BF16 Shared KV @ 64K | Savings vs Per-Visit | SConv FP32 (Always Per-Visit) |
|:---:|---:|---|---:|---:|---|---:|---:|---:|
| **1** | 24 | 4 global + 20 SWA | `1.0781 GiB` | `0.5391 GiB` | 4 global + 20 SWA | `1.0781 GiB` | `0.0%` | `1.83 MiB` |
| **2** | 36 | 6 global + 30 SWA | `1.6172 GiB` | `0.8086 GiB` | 4 global + 20 SWA | **`1.0781 GiB`** | **`-33.3%`** (`-552 MiB`) | `2.74 MiB` |
| **3** | 48 | 8 global + 40 SWA | `2.1562 GiB` | `1.0781 GiB` | 4 global + 20 SWA | **`1.0781 GiB`** | **`-50.0%`** (`-1.08 GiB`) | `3.66 MiB` |
| **4** | 60 | 10 global + 50 SWA | `2.6953 GiB` | `1.3477 GiB` | 4 global + 20 SWA | **`1.0781 GiB`** | **`-60.0%`** (`-1.62 GiB`) | `4.57 MiB` |
| **5** | 72 | 12 global + 60 SWA | `3.2344 GiB` | `1.6172 GiB` | 4 global + 20 SWA | **`1.0781 GiB`** | **`-66.7%`** (`-2.16 GiB`) | `5.48 MiB` |

**RX 7900 XTX (`23.98 GiB` VRAM) Inference Headroom at 64K:**
- Resident text weights: `16.73 GiB` + workspace/runtime overhead `~1.8 GiB` = `18.53 GiB`.
- Remaining VRAM budget for KV cache: **`~5.45 GiB`**.
  - With `loop_share_cache = false` at `P=3`, `1` × 64K BF16 sequence uses `2.16 GiB` (fits batch size `B = 2` at 64K, or `B = 1` at 128K `4.16 GiB`).
  - With `loop_share_cache = true` on `TML-d24-varloop-research`, `1` × 64K BF16 sequence uses **`1.08 GiB`** — doubling GRPO/ELM **parallel rollout batch size from `B = 2 → B = 4`** at 64K (or `B = 8` with FP8 KV!), or unlocking **256K BF16 context (`4.16 GiB`)** on a single 24 GiB RX 7900 XTX!

### 3.2 64K Training VRAM & 3-Tier Offload Checkpointing (`P = 1..5`)

In `forward_backward()` at $T = 65,536$, one BF16 `[T, D]` activation tensor is `65536 × 2304 × 2 = 301,989,888 B = 288.00 MiB`.
- **Peak GPU VRAM is CONSTANT across `P = 1..5`!** Why? Because `tier_cache` keeps only double-buffered Tier-0 staging slots (`2 × 288 MiB = 576 MiB`) plus the active layer's recomputation workspace (`~1.8 GiB`, including chunked Softcap-30 CE `chunk=1024` and MoE chunk-16 dequant buffer) plus resident weights (`16.73 GiB`) + active Block AttnRes stack (`max 4 blocks × 288 MiB = 1.125 GiB`, or streamed via Tier-1) + soft-prompt FP32 params/grads/optimizer (`< 8 MiB` for `K=256`). Total peak VRAM stays **`~20.5–21.5 GiB < 22.5 GiB`** for ALL $P \in \{1..5\}$!
- **Tier-1 Pinned DDR4 Host RAM Checkpoints (`62 GiB` available):**
  - Every layer visit saves its `[T, D]` input (`288 MiB` × $N_{\mathrm{visits}}$). Note that block boundaries (`L0`, `L6`, `L12`, `L18`) are already the saved inputs of those layers! Only the `P - 1` pass-end hidden states $h^{(0)}, \dots, h^{(P-2)}$ (after Layer 17) need an extra slot (`288 MiB` each) to reconstruct $\mathcal{M}^{(p-1)}$ during backward.

| Passes $P$ | Visits | Layer-Input Ckpts (Tier-1 RAM) | Extra Pass-End States | **Total Tier-1 Pinned RAM** | Peak RX 7900 XTX VRAM | Fits 24G VRAM + 62G RAM? |
|:---:|---:|---:|---:|---:|---:|:---:|
| **1** | 24 | `6.75 GiB` | `0.00 GiB` | **`6.75 GiB`** | `~20.8 GiB` | **YES** (massive headroom) |
| **2** | 36 | `10.12 GiB` | `0.28 GiB` | **`10.41 GiB`** | `~21.1 GiB` | **YES** |
| **3** | 48 | `13.50 GiB` | `0.56 GiB` | **`14.06 GiB`** | `~21.1 GiB` | **YES** |
| **4** | 60 | `16.88 GiB` | `0.84 GiB` | **`17.72 GiB`** | `~21.1 GiB` | **YES** |
| **5** | 72 | `20.25 GiB` | `1.12 GiB` | **`21.38 GiB`** | `~21.1 GiB` | **YES** (`~40 GiB` RAM left) |

### 3.3 Exact FLOPs Breakdown (`P = 1..5`)

Per-layer active matmul parameters (`D=2304, Hq=24, Hkv=8, hd=128, d_rel=16, I=1152, topk=8`):
- Attention linear (`wq, wk, wv, wr, gate, sink, wo`): `26.89 M` params (`53.78 MFLOPs/tok`)
- MoE active (`router + 8 experts × 3 × 1152 × 2304`): `64.00 M` params (`127.99 MFLOPs/tok`)
- Per-layer pass-0 total: **`90.89 M`** params (`181.78 MFLOPs/tok`)
- Loop controllers (`4 × rank 64 × 9216`, passes $p \ge 1$ only): **`2.36 M`** params/layer (`4.72 MFLOPs/tok`)
- LM Head (`200058 × 2304`): **`460.93 M`** params (`921.87 MFLOPs/tok`)

| Passes $P$ | Visits | Active GEMM Params | Linear FLOPs/tok | 64K Prefill TFLOPs (Attn %) | 64K Train Ckpt TFLOPs (~4×) | 64K Decode GFLOPs/tok | Rel. Cost vs `P=3` (Decode) |
|:---:|---:|---:|---:|---:|---:|---:|---:|
| **1** | 24 | `2.642 B` | `5.28 GF` | `469.6 TF` (`26.3%`) | `1,878.4 TF` | `8.76 GF` | **`0.524×`** (`-47.6%`) |
| **2** | 36 | `3.761 B` | `7.52 GF` | `677.9 TF` (`27.3%`) | `2,711.7 TF` | `12.73 GF` | **`0.762×`** (`-23.8%`) |
| **3** | 48 | `4.880 B` | `9.76 GF` | `886.2 TF` (`27.8%`) | `3,544.9 TF` | `16.71 GF` | **`1.000×`** (baseline) |
| **4** | 60 | `5.999 B` | `12.00 GF` | `1,094.5 TF` (`28.2%`) | `4,378.1 TF` | `20.68 GF` | **`1.238×`** (`+23.8%`) |
| **5** | 72 | `7.118 B` | `14.24 GF` | `1,302.8 TF` (`28.4%`) | `5,211.3 TF` | `24.65 GF` | **`1.475×`** (`+47.5%`) |

*(Note: Thinking Machines' model card quotes "3.4B active at 1 pass, 5.4B at 3 passes, 7.4B at 5 passes" because it counts the full `embed` + `unembed` vocab tables (~0.92B) and attention/norm/conv buffers; the GEMM-active count above excludes the zero-FLOP embedding lookup.)*

### 3.4 Unified Soft-Prompt (ELM `K=20` + CSPD `K=256`) Reach & Prefix-KV Impact at 64K

Let soft prompt $P_{\mathrm{soft}} \in \mathbb{R}^{K \times 2304}$ be prepended at positions `0..K-1`, with document tokens at `K..65535`:
1. **Direct 1-Hop Attention Reach at Position 65,535:**
   - **Standard SWA-1024 (`pinned_prefix_swa = false`):** SWA layers cannot see `0..K-1` past position `1024 + K`. Direct 1-hop reach occurs through **all global layers**: `2 + 2P` direct global visits (`4` at $P=1$, `6` at $P=2$, `8` at $P=3$, `10` at $P=4$, `12` at $P=5$).
   - **Looped Residual Amplification (Unique to Inkling-2):** Because every loop pass $p \ge 1$ resets `blocks` back to `[B_0]` (`embed_norm(P_soft)`!) and `partial` back to `prelude_partial` (which just passed through Global Layer 5!), **every single pass** re-reads a fresh, undiluted soft-prompt representation through `attn_res` and re-injects it via Global Layers 11 and 17 plus the `LoopMessageBank` controllers! More passes ($P=3 \to 5$) literally multiply soft-prompt gradient highways into far-away 64K tokens (`8 → 12` direct 1-hop global paths).
   - **With `pinned_prefix_swa = true`:** Every SWA layer also attends to `[0..K-1]`, giving `24 + 12(P-1)` direct 1-hop paths (`100%` of visits) for only `+2.0%` (`K=20`) to `+25.0%` (`K=256`) SWA attention FLOPs (`< 0.6%` of total step FLOPs!).
2. **Soft-Prompt Prefix-KV Caching & `loop_share_cache` Invariant:**
   - Prefix-KV memory for `K=256` BF16 soft prompt: `48.0 MiB` (`loop_share_cache=false`, `P=3`) vs **`24.0 MiB`** (`loop_share_cache=true`, constant across `P=1..5`); for ELM `K=20`, only `3.75 MiB` vs `1.88 MiB`.
   - **CRITICAL INVARIANT (`model-hetero`):** When `loop_share_cache = true`, prefilling the soft prompt `P_soft` (`[0..K)`) in a **separate prefix-prefill call** leaves pass `P-1`'s KV in slots `0..K-1`. Subsequent user prompt prefill (`[K..K+L)`) then attends to pass `P-1`'s soft-prompt KV on every pass `0..P-1`, matching single-token decode semantics! Do **not** mix prefix-cached `loop_share_cache=true` with single-chunk `[0..K+L)` prefill if bit-exact reproducibility is expected (document as an explicit behavioral note).

---

## 4. Deep Dive: LoopCD (`arXiv:2610.02185` & `arXiv:2609.24196`)

### 4.1 Exact Equations & Algebraic Equivalence Between Both Papers

Let a looped transformer run $P$ recurrent passes, yielding intermediate state $h_a$ after amateur/contrast pass $a \in \{1, \dots, P-1\}$ (1-indexed; `pass_idx = a - 1`) and final state $h_P$ after pass $P$ (`pass_idx = P - 1`).

#### 1. `LoopCD-Hidden` (Apple `arXiv:2610.02185`, Eq. 2 — **Zero Extra Output Overhead**)
Extrapolate hidden states **before** entering the coda layers and LM head:
$$h' = h_P + \omega \,(h_P - h_a) = (1 + \omega)\,h_P - \omega\,h_a, \qquad \omega \ge 0,$$
$$z' = \mathrm{softcap}_{30}\!\Big(\mathrm{lm\_head}\big(\mathrm{norm}(\mathrm{coda}(h'))\big)\Big), \qquad p' = \mathrm{softmax}(z').$$
- **Inkling-2-Specific Extension (Block AttnRes State):** In `Inkling2Loop`, the loop output entering Coda Layer 18 is the pair $(B_2^{(p)}, h^{(p)})$ (Layer 12 block boundary + Layer 17 output; prelude blocks $B_0, B_1$ are invariant across passes so their difference is identically zero). Therefore, apply Eq. 2 to **both** loop-dependent state tensors before Layer 18:
  $$B_2' = B_2^{(P)} + \omega\,(B_2^{(P)} - B_2^{(a)}), \qquad h' = h^{(P)} + \omega\,(h^{(P)} - h^{(a)}).$$
- **Geometric property (`2610.02185` App. F.2):** Because final RMSNorm discards radial magnitude, `LoopCD-Hidden` acts almost purely as **orthogonal re-ranking** (cosine similarity `0.96` with the orthogonal component of logit contrast) without temperature sharpening, while coda layers damp the contrast slightly (retaining ~65–80% of logit gain behind Inkling-2's 6-layer coda).

#### 2. `LoopCD-Logits` (Apple `arXiv:2610.02185`, Eq. 3–4 + POSTECH `arXiv:2609.24196`, Eq. 2–3)
Evaluate both $h_a$ and $h_P$ through the coda + LM head to obtain logits $z_a, z_P \in \mathbb{R}^{V}$ (or log-probabilities $\log p_a, \log p_P$):

- **Apple Formulation (`2610.02185`, Eq. 3 — CFG / Autoguidance form):**
  $$z' = z_P + \omega\,(z_P - z_a) = (1 + \omega)\,z_P - \omega\,z_a \quad \Longleftrightarrow \quad p'(v) \propto p_P(v)\left(\frac{p_P(v)}{p_a(v)}\right)^{\omega}.$$
- **Apple Adaptive Margin Gating (`2610.02185`, Eq. 4 — eliminates overshoot on confident tokens):**
  Let $p_{P,(1)} \ge p_{P,(2)}$ be the top-2 probabilities of $p_P = \mathrm{softmax}(z_P)$. Set token-wise strength:
  $$\omega_t = \omega_{\max}\,\Big[1 - \big(p_{P,(1)} - p_{P,(2)}\big)\Big].$$
  When top-1 dominates ($p_{P,(1)} - p_{P,(2)} \to 1$), $\omega_t \to 0$ (no perturbation on easy tokens); when top-2 are tied, $\omega_t \to \omega_{\max}$ (full guidance on hard reasoning tokens). Requires zero full-vocab entropy reduction!
- **POSTECH Formulation (`2609.24196`, Eq. 2 — Contrastive Log-Prob + Adaptive Plausibility Constraint):**
  $$s_t(v) = \log p_P(v) - \lambda \log p_a(v), \qquad v \in \mathcal{V}_{\mathrm{head}} = \Big\{v \in \mathcal{V} : p_P(v) \ge \beta_{\mathrm{apc}} \max_{w \in \mathcal{V}} p_P(w)\Big\},$$
  with $s_t(v) = -\infty$ for $v \notin \mathcal{V}_{\mathrm{head}}$ (default $\beta_{\mathrm{apc}} = 0.1$, called $\alpha$ in `2609.24196` Eq. 3; renamed `apc_beta` here to avoid clashing with `alpha`/`omega` guidance strength!).
- **Exact Algebraic Equivalence:**
  $$s_t(v) = \log p_P(v) - \lambda \log p_a(v) = (1 - \lambda)\!\left[\Big(1 + \frac{\lambda}{1-\lambda}\Big)\log p_P(v) - \frac{\lambda}{1-\lambda}\log p_a(v)\right].$$
  So POSTECH's $\lambda \in [0.1, 0.3]$ is mathematically identical to Apple's $\omega = \frac{\lambda}{1 - \lambda} \in [0.11, 0.43]$ **plus** an implicit temperature flattening factor $\tau = \frac{1}{1-\lambda} \in [1.11, 1.43]$ and APC truncation $\beta_{\mathrm{apc}} = 0.1$!
- **Inkling-2 Softcap Ordering:** Compute `z_P` and `z_a` **after** `softcap(30.0)` (or convert both to `log_softmax` after `softcap(30.0)`), apply APC mask using $p_P = \mathrm{softmax}(z_P)$, then compute $z' = z_P + \omega_t(z_P - z_a)$ (or `log p_P - λ log p_a`), and finally apply sampling `temperature` / `top_p` / `top_k`.

### 4.2 Verified Hyperparameters Across Both Papers & Recommended Inkling-2 Defaults

| Parameter | `arXiv:2610.02185` (Apple) | `arXiv:2609.24196` (POSTECH) | **Recommended Default for Inkling-2 / Varloop** |
|---|---|---|---|
| **Mode** | `hidden` (0% overhead) or `logits` | `logits` | **`hidden`** for fast `P=2` rollouts; **`logits` (adaptive)** for max-quality `P=3..5` |
| **Contrast pass (`contrast_pass`)** | `1` (1-indexed; `pass_idx = 0`) for all deterministic-prelude models (Ouro, Parcae, Looped-Qwen3); `6–7` only for Gaussian-noise-init Huginn | `15–30%` of depth (`ℓ_a = 1` for 4-pass Ouro; `ℓ_a = 8` for 32-pass Huginn) | **`1`** (1-indexed, i.e., end of first core pass `pass_idx = 0`! Inkling-2 has a deterministic 6-layer prelude, zero Gaussian noise) |
| **Fixed strength (`alpha` / $\omega$)** | Generation/code: **`0.2–0.3`**; Math CoT: **`0.4–0.5`**; MC scoring: `0.5`; Hidden (deep coda): **`0.3–0.5`** (collapses beyond `0.6–0.8` in gen!) | $\lambda \in \{0.1, 0.2, 0.3\}$ (fixed default: `0.2` Ouro, `0.3` Huginn) | **`0.25`** (Logits fixed gen), **`0.35`** (Hidden gen; slightly higher to offset 6-layer coda damping) |
| **Adaptive cap (`omega_max`)** | Generation: **`0.5–1.0`**; Math reasoning (Ouro-2.6B): **`1.0–1.5`** | N/A (fixed $\lambda$) | **`0.6`** (Logits adaptive gen), **`1.0`** (Math/Code GRPO rollouts) |
| **APC threshold (`apc_beta`)** | Optional (not required when adaptive margin gating is used) | **`0.1`** (mandatory to prevent promoting tail garbage) | **`0.1`** for `LoopCD-Logits` (`0.0` = disabled) |
| **Intra-pass layers as reference?** | **NO** — proven catastrophic (`-20.6` to `-24.9` pts, App. E.3) | **NO** — only completed loop boundaries | **Forbidden** — always contrast completed core pass `a` vs pass `P` |

### 4.3 Evaluating LoopCD Inside `asample()` for GRPO / ELM / TTRL Rollouts

#### Question 1: Can LoopCD cut loop passes from `3 → 2` during rollouts for ~33% faster sampling?
**Exact FLOPs Verdict (Inkling-2 / Varloop Architecture, `#P=6, #R=12, #C=6, V=200K`):**

| Configuration | Effective Visits | Extra Coda+Head? | Linear FLOPs/tok | 64K Decode FLOPs/tok | Speedup vs Unguided `P=3` | Recommended? |
|---|---:|:---:|---:|---:|---:|---|
| Unguided `P = 3` (baseline) | 48 | No | `9.76 GF` (`1.000×`) | `16.71 GF` (`1.000×`) | `1.00×` | Baseline |
| **`TML-varloop P=2 + LoopCD-Hidden`** | **36** | **No** | **`7.52 GF` (`0.771×`)** | **`12.73 GF` (`0.762×`)** | **`1.30×–1.31×` (`-23.8%` FLOPs)** | **YES — best fast rollout mode!** |
| `TML-varloop P=2 + LoopCD-Logits` | 36 + 6 | Yes (2nd Coda+Head) | `9.53 GF` (`0.977×`) | `16.05 GF` (`0.961×`) | `1.02×–1.04×` (`-2.3%` linear) | **NO** — 6-layer coda + 200K head eats savings |
| `P=3 + LoopCD-Hidden` (both models) | 48 | No | `9.76 GF` (`1.000×`) | `16.71 GF` (`1.000×`) | `1.00×` (**0% overhead**) | **YES — free quality boost** |
| `P=3 + LoopCD-Logits` (adaptive+APC) | 48 + 6 | Yes (2nd Coda+Head) | `11.77 GF` (`1.206×`) | `20.03 GF` (`1.199×`) | `0.83×` (`+20.6%` FLOPs) | **YES — max quality for hard TTRL/eval** |

- **Why not 33%?** Even though `3 → 2` cuts the loop core by `33.3%`, Inkling-2 spends `12` layers in Prelude (`6`) + Coda (`6`) plus a `461M`-param `lm_head`. Thus `P=3 → P=2` with **`LoopCD-Hidden`** yields **`~23–25%` real FLOP/latency reduction (`1.30×` faster rollouts)** — still huge when combined with `loop_share_cache = true` (which doubles concurrent rollout batch size from `B=2 → B=4` at 64K)!
- **Checkpoint Gate:** Only run `P=2 + LoopCD-Hidden` on **`TML-d24-varloop-research`** (`is_varloop=true`), because its `P=1` and `P=2` representations were explicitly midtrained through the Coda. On fixed-loop **`Inkling-2-Mini`** (`is_varloop=false`), keep `P=3` and use `LoopCD-Hidden` (`0%` overhead) or `LoopCD-Logits` (`+20.6%`).

#### Question 2: Does LoopCD boost rollout quality for GRPO / TTRL majority voting & ELM?
**YES — strongly, with one critical RL off-policy safeguard:**
1. **Breaking Zero-Advantage Dead Groups in GRPO & ELM:** In `arXiv:2610.02185` Table 1(a) & Table A6, LoopCD boosts **both** `pass@1` (`+7.33` to `+11.45` pts on AIME 2024) and `pass@10` (`+3.18` to `+7.86` pts across Ouro-Thinking & Looped-Qwen3). In GRPO/DR-GRPO and ELM episodic updates, higher `pass@k` directly prevents all-zero reward groups on hard math/coding tasks, and cleaner hard-token predictions (`10.7×` higher flip rate on hard vs easy tokens in `2609.24196` Table 6) dramatically sharpen **TTRL majority voting**!
2. **Exact Off-Policy Importance Sampling in Tinker (`asample` → `forward_backward`):**
   - `asample()` **MUST** return `log_softmax(z')` (the **LoopCD-guided** log-probabilities) as `sequences[i].logprobs` when `loopcd.enabled == true`.
   - `forward_backward()` runs standard unguided `P`-pass forward/backward (never backprop through LoopCD!) to compute $\log \pi_\theta(y_t \mid y_{<t})$.
   - Tinker's `ppo` / `dr_grpo` / `cispo` / `importance_sampling` loss then forms the exact importance ratio $\rho_t = \exp(\log \pi_\theta(y_t) - \log \pi_{\mathrm{LoopCD}}(y_t))$ with clipping `[1 - ε_low, 1 + ε_high]`. Because LoopCD leaves ~85–94% of tokens nearly unchanged (`JSD ≈ 0.01–0.05 bits`), effective sample size (ESS) stays near `1.0` while rollouts stay mathematically valid off-policy samples!
3. **Read-Only Coda KV / SConv Rule for `LoopCD-Logits`:**
   - When `mode == .logits` runs the amateur state `(B_2^{(a)}, h^{(a)})` through Coda layers `18..23`, it **MUST NOT** mutate the Coda KV cache or Coda SConv states! Implementation in `inkling2.zig`: pass `readonly_cache: bool = true` for the amateur coda pass (reading `[0..t-1]` from Coda KV/SConv plus the amateur token's own local `K_t^{(a)}, V_t^{(a)}` in registers/scratch), while the expert pass `(B_2^{(P)}, h^{(P)})` runs with `readonly_cache = false` and commits position `t` to the Coda KV & SConv caches.

---

## 5. Concrete Engineering Specification for `@model-hetero` and `@tinker-server`

### 5.1 `src/model/config.zig` (`@model-hetero`)

Add/enforce the following exact structs and validation rules:

```zig
pub const LoopConfig = struct {
    core_start: u32 = 6,
    core_end: u32 = 18,
    num_passes: u32 = 3,          // Active pass count P
    checkpoint_num_passes: u32 = 3, // Original config.json value (for validation)
    gate_rank: u32 = 64,
    is_varloop: bool = false,     // true for TML-d24-varloop-research
    loop_share_cache: bool = false, // Inference-only; requires is_varloop == true
};

pub const LoopCDMode = enum {
    hidden, // Zero extra coda/LM-head FLOPs; extrapolates (B_2, partial) before Layer 18
    logits, // 2nd read-only coda+LM-head pass; supports adaptive margin + APC
};

pub const LoopCDConfig = struct {
    enabled: bool = false,
    mode: LoopCDMode = .hidden,
    alpha: f32 = 0.35,            // Fixed guidance strength ω (hidden: 0.35, logits: 0.25)
    contrast_pass: u32 = 1,       // 1-indexed amateur pass a ∈ [1, num_passes - 1]
    adaptive_margin: bool = false, // Logits only: ω_t = omega_max * (1 - (p1 - p2))
    omega_max: f32 = 0.6,         // Cap when adaptive_margin == true
    apc_beta: f32 = 0.1,          // Logits only: Adaptive Plausibility Constraint (0 = off)
};
```

**Mandatory Validation Rules (`validateLoopOverride`):**
1. If `override_num_passes != null`:
   - Reject (`error.FixedLoopModel`) if `!cfg.loop_config.is_varloop and override_num_passes.? != cfg.loop_config.checkpoint_num_passes`.
   - If `is_varloop == true`: require `1 <= override_num_passes.? <= 8` (warn if `> 5`, trained range is `1..5`).
2. If `loop_share_cache == true`:
   - Reject (`error.FixedLoopModel`) if `!cfg.loop_config.is_varloop` (unless an explicit `--force-share-cache` research flag is passed).
   - **Always force `loop_share_cache = false` during `forwardBackward()`** (training path).
3. If `loopcd.enabled == true`:
   - Require `active_num_passes >= 2` and `1 <= loopcd.contrast_pass < active_num_passes` (otherwise silently bypass LoopCD or return `error.InvalidLoopCDPass`).
   - Require `loopcd.alpha >= 0.0` and `0.0 <= loopcd.apc_beta < 1.0`.
   - If `loopcd.mode == .hidden` and `loopcd.adaptive_margin == true`, return `error.UnsupportedAdaptiveHidden` (adaptive margin requires `z_P`, which only exists in `.logits` mode).

### 5.2 `src/model/kv_cache.zig` (`@model-hetero`)

Implement the exact SGLang-verified dual layer-ID indexing:

```zig
pub fn numLayerVisits(cfg: TextConfig) u32 {
    const core_len = cfg.loop_config.core_end - cfg.loop_config.core_start;
    return cfg.num_hidden_layers + (cfg.loop_config.num_passes - 1) * core_len;
}

/// Conv-state slot index: ALWAYS per-visit (0 .. numLayerVisits - 1)
pub fn convLayerId(cfg: TextConfig, layer_id: u32, pass_idx: u32) u32 {
    if (pass_idx == 0) return layer_id;
    const core_len = cfg.loop_config.core_end - cfg.loop_config.core_start;
    return cfg.num_hidden_layers + (pass_idx - 1) * core_len + (layer_id - cfg.loop_config.core_start);
}

/// KV cache slot index: collapses to physical `layer_id` (0..23) when `loop_share_cache == true`
pub fn kvCacheLayerId(cfg: TextConfig, layer_id: u32, pass_idx: u32) u32 {
    if (cfg.loop_config.loop_share_cache) return layer_id;
    return convLayerId(cfg, layer_id, pass_idx);
}
```

- **Allocation Sizing:**
  - Allocate `kv_slots = if (cfg.loop_config.loop_share_cache) cfg.num_hidden_layers else numLayerVisits(cfg)`.
  - Global KV streams: `4` (shared) vs `2 + 2*P` (per-visit), each `[max_seq, 2, 8, 128]`.
  - SWA KV streams: `20` (shared) vs `10 + 10*P` (per-visit), each `[sliding_window_size, 2, 8, 128]`.
  - SConv state slots: **ALWAYS** `numLayerVisits(cfg)` × 4 (`k`, `v`, `attn`, `mlp`).
- **Read-Only Flag for `LoopCD-Logits` Coda Pass:**
  - Add `readonly_cache: bool` parameter to `kv_cache.appendAndAttend(...)` and `sconv.step(...)` so the amateur coda pass reads `[0..t-1]` without overwriting position `t` or advancing `seq_len` / conv ring pointers.

### 5.3 `src/model/inkling2.zig` (`@model-hetero`)

Exact execution hooks inside `sample()` (`pass_idx` is 0-indexed, `0 .. P-1`):
1. Run Prelude `layers[0..core_start]` once; save `(prelude_partial, prelude_blocks)`.
2. For `pass_idx = 0 .. P - 1`:
   - If `pass_idx > 0`: construct `LoopMessageBank` from `(prev_B2, prev_partial)` and reset `(partial, blocks) = (prelude_partial, prelude_blocks)`.
   - Run Core `layers[core_start..core_end]` with `kv_id = kvCacheLayerId(layer_id, pass_idx)`, `conv_id = convLayerId(layer_id, pass_idx)`.
   - **LoopCD Capture Hook:** If `loopcd.enabled and (pass_idx + 1) == loopcd.contrast_pass`:
     - Copy `(blocks[last], partial)` (i.e., `B_2^{(a)}` and `h^{(a)}`) into two tiny pre-allocated scratch buffers (`2 × D × sizeof(f32)` per active decode token).
3. After final pass `P - 1` completes (holding `(B_2^{(P)}, h^{(P)})`):
   - **Branch A (`!loopcd.enabled`):** Run Coda `layers[core_end..num_hidden_layers]` → `final_input` → `norm` → `lm_head` → `softcap(30.0)`.
   - **Branch B (`loopcd.enabled and loopcd.mode == .hidden`):**
     - In-place vector kernel (FP32):
       `B_2' = B_2^{(P)} + alpha * (B_2^{(P)} - B_2^{(a)})`
       `h'   = h^{(P)}   + alpha * (h^{(P)}   - h^{(a)})`
     - Run Coda `18..23` → `final_input` → `norm` → `lm_head` → `softcap(30.0)` **once** (`1.000×` FLOPs!).
   - **Branch C (`loopcd.enabled and loopcd.mode == .logits`):**
     - Run Coda `18..23` → `final_input` → `norm` → `lm_head` → `softcap(30.0)` on `(B_2^{(P)}, h^{(P)})` with `readonly_cache = false` -> `z_P`.
     - Run Coda `18..23` → `final_input` → `norm` → `lm_head` → `softcap(30.0)` on `(B_2^{(a)}, h^{(a)})` with `readonly_cache = true` -> `z_a`.
     - Compute `p_P = softmax(z_P)` (and top-2 `p1, p2` if `adaptive_margin`).
     - Compute `w = if (adaptive_margin) omega_max * (1.0 - (p1 - p2)) else alpha`.
     - For each vocab entry `v`: if `apc_beta > 0 and p_P[v] < apc_beta * p1`, set `z'[v] = -inf`, else `z'[v] = z_P[v] + w * (z_P[v] - z_a[v])`.
4. Compute `guided_logprobs = log_softmax(z')` (return `guided_logprobs[sampled_tok]` in `SampleResponse` for unbiased RL importance sampling!).

### 5.4 `src/server/tinker_types.zig` & `src/main.zig` (`@tinker-server`)

1. **`CreateModelRequest.user_metadata` fields** (parsed alongside `adapter`, `mode`, `num_tokens`, `optimizer`, `pinned_prefix_swa`):
   - `"is_varloop": bool` (optional override for synthetic tests; for real checkpoints, read from `config.json`)
   - `"num_passes": u32` (optional; validated against `is_varloop`)
   - `"loop_share_cache": bool` (optional; default `false`, gated on `is_varloop`)
2. **`SampleRequest` (`POST /api/v1/asample`) sampling params / metadata extensions:**
   - `"num_passes": ?u32` (per-request pass override on `varloop` sampling sessions, e.g., `2` for fast rollouts vs `4` for hard evals!)
   - `"loop_share_cache": ?bool`
   - `"loopcd"`: JSON object `{ "enabled": bool, "mode": "hidden" | "logits", "alpha": f32, "contrast_pass": u32, "adaptive_margin": bool, "omega_max": f32, "apc_beta": f32 }`
3. **CLI flags in `src/main.zig`:**
   - `--loop-num-passes <1..5>` (default from checkpoint `config.json`)
   - `--loop-share-cache` (enables shared KV cache when `is_varloop=true`)
   - `--loopcd <off|hidden|logits>` (plus `--loopcd-alpha <f32>`, `--loopcd-contrast-pass <u32>`, `--loopcd-adaptive`, `--loopcd-apc-beta <f32>`)
4. **Recommended Operational Presets for Tinker Users:**
   - **Production / High-Accuracy SFT+RL (`Inkling-2-Mini`):** `P=3`, `loop_share_cache=false`, `loopcd=hidden (alpha=0.35)` during `asample()` for free rollout uplift.
   - **Fast 64K GRPO / ELM Rollouts (`TML-d24-varloop-research`):** `P=2`, `loop_share_cache=true`, `loopcd=hidden (alpha=0.35, contrast_pass=1)` -> **`1.30×` faster decode + `2×` rollout batch size at 64K (`1.08 GiB`/seq)** while recovering near-`P=3` quality!
   - **Hard Math/Code TTRL Majority Voting (`TML-d24-varloop-research`):** `P=3` or `P=4`, `loop_share_cache=true`, `loopcd=logits (adaptive_margin=true, omega_max=0.8, apc_beta=0.1, contrast_pass=1)`.
