# Inkling 2 Mini Model-Specific Tinker Server in Zig (RX 7900 XTX, 64K Context, Unified Soft-Prompt ELM + CSPD)

> [!IMPORTANT]
> **Architecture Pivot:** This blueprint replaces heavy 128-expert MoE LoRA (`409M+` params, unmergeable into NVFP4/MXFP8) with a **Unified Input-Space Soft-Prompt Engine** supporting both **ELM (`arXiv:2606.17803`, `K=20`, direct on-policy DR-GRPO + experiential memory retrieval)** and **CSPD (`arXiv:2611.27376`, `K=256`, Muon distillation + zero-training skill composition)**, backed by **3-tier async caching/offloading** and **heterogeneous RX 7900 XTX + AVX2 CPU + Intel UHD 630 iGPU compute** in **Zig 0.17.1 + ROCm 10.2.0**.

---

## 1. Executive Verdict: Why Unified Soft-Prompt (ELM + CSPD) + Heterogeneous Offload Wins

1. **Zero LoRA kernels & 700×–8,800× fewer trainable parameters:**
   - **ELM (`K = 20`):** `20 × 2304 = 46,080` params (**180 KiB** stored, **~540 KiB** FP32 + AdamW on GPU) — trained directly with on-policy **DR-GRPO** in 2–10 steps.
   - **CSPD (`K = 256`):** `256 × 2304 = 589,824` params (**2.25 MiB** stored, **~6.8 MiB** FP32 + Muon on GPU) — distills RL teachers and composes by concatenation `[P1; P2; ...]`.
   - **Native `sample()` throughput:** Keeps all 17.59 GiB NVFP4/MXFP8 base weights frozen and resident in VRAM → **~98.5–100% native decode speed** (2.4×–4.1× faster than unmerged LoRA) and full compatibility with Inkling 2 Mini's bundled **DSpark `mtp.safetensors`** speculator!
2. **Only 8 of 48 logical passes are global attention:** 40 passes use SWA-1024; only 8 passes (`L5`, `L11×3`, `L17×3`, `L23`) are full 64K global attention → **2.16 GiB** total 64K KV cache, and optional **prefix-pinned SWA** flag in our custom RDNA3 FlashAttention-2 kernel (`[0..K) ∪ [i-1024..i]`) lets us empirically test global-only vs. full-layer soft-prompt reach at 64K.
3. **3-Tier Async Caching/Offloading hides 100% of PCIe 3.0 latency:**
   - **Tier 0 (RX 7900 XTX 23.98 GiB VRAM):** 17.59 GiB native weights (or 16.73 GiB with `embed.weight` on CPU) + 1.85 GiB 1-layer workspace + 0.58 GiB double-buffered DMA staging + `< 7 MiB` soft-prompt state → **~20.1–20.9 GiB peak VRAM** (**3.0–3.9 GiB** safety margin!).
   - **Tier 1 (62 GiB Pinned DDR4 RAM):** 48-layer activation checkpoints (`13.5 GiB`) + 8 Block AttnRes summaries (`2.25 GiB`) + cross-pass loop states (`~2.2 GiB`) + CPU `embed.weight` (`0.86 GiB`) + ELM memory pool. Async HIP `copy_stream` transfers 288 MiB in **24.2 ms** while compute runs **360–720 ms/layer** (15×–30× overlap!).
   - **Tier 2 (SSD/NVMe `mmap` / spill):** Persistent ELM memory library (`10,000` memories = `1.8 GB`), CSPD skill library, and optional checkpoint spill for multi-sequence microbatches or `128K+` contexts.
4. **Heterogeneous Compute Roles (Honest, Critical-Path-Safe Split):**
   - **RX 7900 XTX (`gfx1100`, ROCm 10.2 `libamdhip64` + `libhiprtc` + `libhipblaslt`):** All 48-pass forward/backward compute, custom Wave32 FlashAttention-2, NVFP4/MXFP8 MoE, chunked softcap-30 CE, and `sample()`.
   - **Intel Core i5-10400 (6C/12T AVX2):** Tinker HTTP/JSON server, zero-copy `embed.weight` gather (`< 5 ms`), async Tier-1/Tier-2 cache orchestration, and parallel programmatic RL verifiers.
   - **Intel UHD Graphics 630 iGPU (Vulkan 1.4.318 Mesa 25.2.8, zero-PCIe shared DDR4):** Off-critical-path shared-memory compute — background ELM cosine-similarity memory retrieval (`input` & `KV` keys over thousands of memories in DDR4) and optional async Tier-1 checkpoint quantization/compression without stalling CPU cores or the RX 7900 XTX.

### Expected Performance Envelope (`T = 65,536`, Batch = 1, Unified Soft-Prompt)
- **Forward FLOPs:** ~**874 TFLOP** (`48` logical passes + unembed)
- **Soft-Prompt Forward + Backward FLOPs** (with 1-layer activation recomputation, ~3× fwd): ~**2,610 TFLOP**
- **Estimated 64K step time:** **~40–64 seconds / 64K step** (**~1,020–1,640 tokens/sec** effective training throughput), with **2.4×–4× faster GRPO `asample()` rollouts** than unmerged LoRA.

---

## 2. Verified Workstation Hardware & Software Constraints

Measured live on this machine post-upgrade:

| Component | Verified Spec | Engineering Impact |
| :--- | :--- | :--- |
| **GPU** | AMD Radeon RX 7900 XTX (`gfx1100`, RDNA3, 96 CUs, Wave32, 350W–402W PPT) | Hardware `v_wmma_*` supports **BF16, FP16, INT8, INT4** — **NO native FP8 or FP4 WMMA**. NVFP4/MXFP8 weights must be dequantized on-the-fly to BF16 in registers/LDS before WMMA. |
| **VRAM** | **24,560 MB (23.98 GiB)** GDDR6, 384-bit (~960 GB/s), **32G Resizable BAR enabled** | Tightly fits 17.59 GiB native weights + ~2.0 GiB per-layer scratch + LoRA + double-buffered DMA staging. |
| **PCIe Link** | **PCIe 3.0 x16** (`8.0 GT/s × 16`, Comet Lake CPU limit) → ~12.5 GB/s effective | Fast enough to hide 288 MiB activation checkpoints (24 ms vs 360+ ms compute), and even MoE weight streaming (46–84 ms/layer) if needed for higher LoRA ranks. |
| **CPU & RAM** | Intel Core i5-10400 (6C/12T, **AVX2 + FMA**, no AVX-512), **62 GiB RAM** (~59 GiB free) | Ample pinned host RAM for 48-layer activation checkpoints (~16–18 GiB), CPU FP32 AdamW optimizer states (~6–12 GiB), and optional `embed.weight` / MoE weight staging. |
| **ROCm Stack** | **ROCm 10.2.0** (`/opt/rocm/core-10.2`), AMD Clang 24, `libamdhip64`, `libhipblaslt`, `libhiprtc`, `libhipfile`, `ck_tile` (`fmha_fwd` + `fmha_bwd` headers) | **Note:** Currently only runtime (`amdrocm10.2-gfx1100`) is installed; `/opt/rocm/core-10.2/include/` has `ck_tile` but lacks `hip/` and `hipblaslt/` headers. Install `rocmdev` (`amdrocm-core-devel`, `amdrocm-runtime-devel`, `amdrocm-blas-dev`) before building. |
| **Storage** | `/` is on `sda` (**ST1000VX001 spinning SATA HDD**); `sdb` is 447G SATA SSD; `nvme0n1` is 2TB WD_BLACK SN7100 NVMe (currently NTFS) | **Trap to avoid:** Loading a 19.5 GB checkpoint or saving LoRA snapshots on the spinning HDD (`~150 MB/s`) takes ~2+ minutes. Store model weights & Tinker checkpoints on the SSD or an ext4 partition on the NVMe (`~3–7 GB/s`). |
| **Zig** | Not yet installed (`zig: command not found`) | Install latest Zig release (e.g., `0.15.x` / `0.16.x` / `0.17.x` from ziglang.org). |

---

## 3. Exact Inkling 2 Mini Architecture (Everything Generic Trainers Miss)

Inspected directly from `thinkingmachines/Inkling-2-Mini` (`config.json`, `hf_quant_config.json`, `model-00001-of-00001.safetensors`, and `modeling_inkling2_loop.py`). Because this is a **model-specific** engine, hardcoding this exact graph eliminates dynamic-graph overhead and makes fused backward passes vastly cleaner.

### 3.1 Core Dimensions & Layer Topology
- **Hidden size (`D`):** `2304`
- **Vocab size (`V`):** `201,024` (`200,058` unpadded), **untied** `embed.weight` and `unembed.weight` (both BF16 `[201024, 2304]`)
- **Physical layers:** `24` → **Logical passes:** `48`
  - **Prelude:** Physical layers `0..5` (1 pass)
  - **Loop Core:** Physical layers `6..17` (**3 passes**, `num_passes = 3`, shared weights across passes!)
  - **Coda:** Physical layers `18..23` (1 pass)
- **Hybrid Attention Schedule:**
  - **Local SWA (`sliding_window_size = 1024`):** Physical layers `0–4, 6–10, 12–16, 18–22` (20 physical → **40 logical passes**)
  - **Global Full Attention:** Physical layers `5, 11, 17, 23` (4 physical → **8 logical passes**: `L5`, `L11×3`, `L17×3`, `L23`)
- **Attention Heads (GQA):** `H_q = 24`, `H_kv = 8`, `head_dim = 128` (`Q_dim = 3072`, `KV_dim = 1024`), no Q/O bias.
- **MoE FFN (every layer):** `128` routed experts, `top_k = 8`, `0` shared experts, SwiGLU `intermediate_size = 1152`, sigmoid router with bias (`use_gate_bias = true`), `route_scale = 8.0`.

### 3.2 Seven Non-Standard Architectural Mechanics You MUST Implement Exactly

1. **NoPE + Query-Dependent Relative Position Bias (`d_rel = 16`, `rel_extent = 1024`):**
   - No rotary embeddings in the text decoder.
   - `r = wr_du(x)` has shape `[T, 24, 16]` (`wr_du.weight` is `[384, 2304]`).
   - `rel_logits = r @ rel_logits_proj.proj` (`[16, 1024]`) → shape `[H_q, T, 1024]`.
   - For query `i` and key `j <= i`: if `0 <= i - j < 1024`, add `rel_logits[h, i, i - j]` to the attention logit `S[h, i, j]`; **otherwise add `0.0`**.
2. **Per-Token, Per-Head Learnable Attention Sink (`attn_sink_proj.weight` `[24, 2304]`):**
   - Computes scalar `sink[h, i]` per query token and head, appended as an extra virtual key with value `0` in softmax:
     $$\text{softmax\_denom}_i = e^{\text{sink}_i - m_i} + \sum_{j \le i} e^{S_{ij} - m_i}$$
   - In FlashAttention, this is trivial: initialize `m_i = sink[h, i]`, `l_i = 1.0`, `O_i = 0` before iterating KV tiles!
3. **L2-Clipped Q/R, Log-Length Temperature Scaling, Value Norm, and Output Gate:**
   - `q_l2_clip` (`threshold = 22.6274 = 16√2`, learnable `.scale`) and `rel_l2_clip` (`threshold = 8.0`, learnable `.scale`).
   - On **global layers (`5, 11, 17, 23`)**, multiply Q and R by $\tau(\text{pos}) = 1 + 0.1 \cdot \ln(\max((\text{pos}+1)/8192,\, 1))$.
   - **Unweighted RMSNorm on V** (`use_value_norm_no_gamma = true`).
   - **Gated Attention Output:** `out = wo_ud(attn_out * act(gate_attn(x)))` (`gate_attn.weight` is `[3072, 2304]`).
4. **4-Tap Causal Short Convolutions (`sconv_kernel_size = 4`):**
   - Present on attention input (`attn_sconv`), MLP input (`mlp_sconv`), K (`k_sconv`), and V (`v_sconv`).
   - **Critical difference between local and global layers:** Local layers use static depthwise conv weights (`[C, 1, 4]`), whereas **global layers (`5, 11, 17, 23`)** use **dynamic input-dependent `k_sconv` / `v_sconv`** (`static_w [4, 1024]` + `weight_proj [32, 2304]`) AND separate `q_input_norm`, `k_input_norm`, `v_input_norm`.
5. **Block Attention Residuals (`attn_res`, `n_layers_per_attn_res_block = 6`):**
   - Every 6 layers forms a block summary; each sublayer (`attn` / `mlp`) computes a learned depth-wise softmax attention (`attn_queries.{0..23}`, `mlp_queries.{0..23}`, `output_query`, FP32 `[2304]`) over previous block summaries + the current partial block state (with `attn_res_normalize_values = true`).
   - **Backward implication:** You must keep the **8 block summary tensors** (`8 × 288 MiB = 2.25 GiB`, easily stored in pinned CPU RAM alongside layer checkpoints) so backward can propagate gradients into every preceding block!
6. **Looped Core Cross-Pass Controllers (Layers 6–17, Passes 2 & 3):**
   - `middle_cycle_cross_pass_queries` & `middle_cycle_cross_pass_kv_queries` aggregate cross-pass messages from prior loop iterations via `Inkling2LoopMessageAttentionResidual`.
   - Per-layer rank-64 `Inkling2LoopMessageGate` controllers (`controllers.{attn,k,v,mlp}.{down_weight [64, 4608], forget_weight [2304, 64], gain_weight [2304, 64]}`) blend the current hidden state with the cross-pass message:
     $$\text{out} = (1 - \tanh(W_{\text{forget}} z)) \odot h + \tanh(W_{\text{gain}} z) \odot m, \quad z = W_{\text{down}} [h; m]$$
   - **Backward implication (BPTT through 3 passes):** Because physical weights in layers `6..17` (and their LoRA adapters) are reused 3 times, backward traverses Pass 3 → Pass 2 → Pass 1 and **accumulates** LoRA gradients across all 3 passes into the same physical LoRA `dA`/`dB` buffers, while propagating cross-pass message gradients back to earlier passes!
7. **Softcaps Everywhere:**
   - MoE SwiGLU: `mlp_gate_softcap = 4.0`, `mlp_up_softcap = 25.0` (softcap $\alpha \tanh(x / \alpha)$ — derivative is simply $\text{sech}^2(x/\alpha) = 1 - \tanh^2(x/\alpha)$!).
   - Final logits: `final_logit_softcapping = 30.0` before cross-entropy.

### 3.3 Byte-Exact Checkpoint Breakdown (`model-00001-of-00001.safetensors`)

| Tensor Group | Storage Format | Size (GB) | Size (GiB) | Notes |
| :--- | :--- | ---: | ---: | :--- |
| `moe_experts_L0_19` | **NVFP4** (`U8` packed 2×FP4 `[1,16]` + `F8_E4M3` scale + `amax_denom`) | 11.466 | **10.679** | 20 layers × 128 experts (`w13`, `w2`) |
| `moe_experts_L20_23` | **MXFP8** (`F8_E4M3` `[32,32]` + `U8` `ue8m0` scale) | 4.204 | **3.916** | 4 coda layers × 128 experts |
| `llm_embed` + `llm_unembed` | **BF16** (`[201024, 2304]` each) | 1.853 | **1.725** | 926 MB each (untied) |
| `llm_attn_norms_router_sconv` | **BF16** / `F32` | 1.309 | **1.219** | Dense attention, norms, routers, sconv |
| `loop_controllers` + `attn_res` | **BF16** / `F32` | 0.058 | **0.053** | Rank-64 gates + block AttnRes queries |
| **Text-Only Total** | Mixed NVFP4/MXFP8/BF16 | **18.889** | **17.592** | **Loaded for text-only Tinker server** |
| `vision_encoder` *(optional)* | BF16 (`model.visual.*`) | 0.637 | 0.593 | Skip unless multimodal training is needed |
| `mtp.safetensors` *(optional)* | BF16 (3-layer DSpark drafter) | 0.636 | 0.592 | Optional speculative decode for `sample()` |

---

## 4. Multi-Tiered Memory & Heterogeneous Compute Architecture (64K Context)

### 4.1 Three Traps Eliminated by This Design
1. **Materializing 64K logits (`24.54 GiB`):** Solved by **Chunked Fused Softcap-30 Cross-Entropy** (`chunk_T = 1024` → **785 MiB** FP32 logits), outputting exact loss, per-token logprobs, and `dH`.
2. **All-128-Expert MoE LoRA (`409M+` params / unmergeable NVFP4):** Eliminated completely by **Unified Input-Space Soft Prompts** (`ELM K=20` = **540 KiB** on GPU; `CSPD K=256` = **6.8 MiB** on GPU). Zero MoE adapter kernels, zero CPU AdamW offload, and full native `sample()` speed!
3. **48-Layer 64K Activation Checkpoints (`~18 GiB`):** Solved by a **3-Tier Async Caching/Offloading Hierarchy** using a dedicated HIP `copy_stream` double-buffered against `compute_stream`:
   - **Tier 0 (RX 7900 XTX VRAM — 23.98 GiB):** Resident base weights + 1-layer recompute workspace + `2 × 288 MiB` DMA staging buffers.
   - **Tier 1 (Pinned DDR4 RAM — 62 GiB):** 48 logical layer inputs (`13.5 GiB`), 8 Block AttnRes summaries (`2.25 GiB`), cross-pass loop states (`~2.2 GiB`), CPU-resident `embed.weight` (`0.86 GiB`), and hot ELM experiential memories. PCIe 3.0 x16 transfer (`24.2 ms`) is **15×–30× faster** than layer compute (`360–720 ms`) → **0 ms exposed stall**.
   - **Tier 2 (SSD / NVMe Spill & Persistent Store):** `mmap`/async spill for multi-sequence microbatches or `128K+` contexts, plus persistent ELM memory pool (`10,000` memories = `1.8 GB`) and CSPD skill library.

### 4.2 Exact Peak VRAM & Heterogeneous Topology (`T = 65,536`, Unified Soft-Prompt)

```mermaid
flowchart LR
    subgraph TIER2["Tier 2: SSD / NVMe Storage"]
        MEMDISK["ELM Memory Pool (180 KiB/mem)<br/>+ CSPD Skill Prompts (2.25 MiB/skill)"]
        SPILL["Optional Checkpoint Spill<br/>(Multi-seq / 128K+ contexts)"]
    end

    subgraph HOST["Tier 1: Host Pinned DDR4 (62 GiB) + Heterogeneous Compute"]
        CKPT["48x Layer Checkpoints + 8x AttnRes<br/>+ Loop States (~18.0 GiB)"]
        CPU["Intel i5-10400 (6C/12T AVX2)<br/>Tinker HTTP, embed.weight (0.86 GiB),<br/>Parallel RL Verifiers"]
        IGPU["Intel UHD 630 iGPU (Vulkan 1.4)<br/>Zero-PCIe Shared-RAM ELM Cosine<br/>Retrieval & Async Ckpt Compression"]
    end

    subgraph GPU["Tier 0: RX 7900 XTX VRAM (23.98 GiB, ~20.1–20.9 GiB peak)"]
        W["Frozen Base Weights (Text-Only)<br/>NVFP4 L0–19: 10.68 GiB<br/>MXFP8 L20–23: 3.92 GiB<br/>Dense+Unembed: 2.13 GiB"]
        SP["Unified Soft Prompt (FP32 + Muon/AdamW)<br/>ELM K=20: 0.5 MiB | CSPD K=256: 6.8 MiB"]
        WORK["1-Layer Recompute Workspace<br/>Attn (1.46 GiB) / MoE-16 (0.58 GiB)<br/>OR Chunked CE-1024 (0.79 GiB)"]
        DMA["Double-Buffered DMA Staging<br/>+ hipBLASLt Scratch (~1.5 GiB)"]
    end

    MEMDISK <--> HOST
    SPILL <--> CKPT
    CKPT <-->|"PCIe 3.0 x16 Async DMA<br/>288 MiB = 24 ms vs 360–720 ms compute"| DMA
    CPU -->|"64K token gather (22 ms)"| DMA
    IGPU --- CKPT
```

| VRAM Allocation (`T = 65,536`, Unified Soft-Prompt) | All Weights in VRAM | With `embed.weight` on CPU (Recommended) |
| :--- | ---: | ---: |
| Frozen base weights (text-only NVFP4 + MXFP8 + BF16) | 17.59 GiB | **16.73 GiB** |
| Soft prompt + optimizer (CSPD `K=256` Muon / ELM `K=20` AdamW) | 0.01 GiB | **0.01 GiB** |
| Peak 1-layer workspace (Attn 1.46 GiB, MoE chunk-16 0.58 GiB, or CE-1024 0.79 GiB) | 1.85 GiB | **1.85 GiB** |
| Double-buffered DMA staging + `hipBLASLt` scratch + ROCm context | 1.50 GiB | **1.50 GiB** |
| **Total Peak VRAM** | **20.95 GiB** | **20.09 GiB** |
| **Headroom on 23.98 GiB RX 7900 XTX** | **3.03 GiB** | **3.89 GiB** |

> [!TIP]
> **64K `sample()` Rollouts:** With `embed.weight` on CPU (`16.73 GiB` GPU weights) and hybrid 64K KV cache (`8 global × 65536 + 40 SWA × 1024 = 2.16 GiB`), total inference VRAM at 64K is only **~19.5 GiB**—leaving room even for the bundled **DSpark `mtp.safetensors` speculator (`0.59 GiB`)** for 2×–3× faster GRPO rollouts!

---

## 5. Zig + ROCm 10.2 (`gfx1100`) Compute Architecture

### 5.1 Crucial Toolchain Decision: Zig Host + HIP/LLVM-24 Device Kernels (NOT Pure Zig `amdgcn`)

Zig has an experimental `amdgcn-amdhsa` LLVM target, **but you should NOT write your RDNA3 WMMA/FlashAttention/MoE device kernels in Zig `amdgcn`**:
- Zig's `amdgcn` backend lacks ergonomic exposure to RDNA3-specific WMMA intrinsics (`__builtin_amdgcn_wmma_f32_16x16x16_bf16`), `ds_bpermute` / DPP wave32 shuffles, LDS bank-conflict swizzling, and ROCm's `ck_tile` template library.
- Meanwhile, your machine already has **ROCm 10.2.0** with **AMD Clang 24 (`hipcc`)**, **`libhipblaslt.so`**, **`libhiprtc.so`**, and **`ck_tile`** headers!

**Recommended Hybrid Architecture (Clean, Zero-Python, Single Binary):**
- **Everything on Host in Zig (`build.zig`):**
  - HTTP/1.1 server (`std.http.Server`) implementing Tinker `/api/v1/*`
  - Async job scheduler & future store (training queue + sampling queue)
  - Zero-copy `mmap` safetensors loader & NVFP4/MXFP8/BF16 tensor manager
  - Deterministic static VRAM Arena Allocator (zero `hipMalloc`/`hipFree` during training → zero fragmentation!)
  - Graph executor (hardcoded Inkling-2-Mini 48-pass forward & manual checkpointed backward + BPTT through the 3 loop passes)
  - Multithreaded AVX2 CPU FP32 AdamW optimizer (`@Vector(8, f32)`)
  - Tinker loss functions (SFT CE, PPO, CISPO, DRO, GSPO, importance sampling)
  - Direct C ABI bindings (`@cImport` or handwritten `extern "c"` bindings) to `libamdhip64`, `libhipblaslt`, and your own thin C-ABI GPU kernel library (`libinkling_kernels.a` / `.hsaco` compiled by `build.zig` invoking `/opt/rocm/core-10.2/lib/llvm/bin/clang++ --offload-arch=gfx1100`!).

### 5.2 Kernel Inventory (Only ~14 Kernels Needed for the Entire Model!)

Because this is a **model-specific** engine, you do NOT need a general autograd framework. You only need a small, razor-sharp set of kernels targeting `gfx1100` (Wave32):

| Category | Kernels (Forward + Backward) | Implementation Strategy on `gfx1100` |
| :--- | :--- | :--- |
| **1. Dense GEMMs** | `wq`, `wk`, `wv`, `wo`, `gate_attn`, `wr`, `unembed`, LoRA `A`/`B`, rank-64 loop controllers | **`libhipblaslt.so`** (`hipblasLtMatmul`, BF16 inputs → FP32 accum → BF16/FP32 output). Already tuned for `gfx1100` WMMA! |
| **2. MoE Grouped Dequant-GEMM (The #1 Hotspot: 46% of FLOPs)** | `w13` (`NVFP4` L0–19, `MXFP8` L20–23), `w2`, plus backward `dX` (and LoRA `dA`/`dB`) | **Two-stage path:**<br>• **Phase 1 (Fast to build):** Process **16 experts per chunk** — fused HIP kernel dequantizes active chunk's NVFP4/MXFP8 weights into a ~160 MiB BF16 staging buffer, then calls batched/grouped **`hipBLASLt`** BF16 GEMM (`~55–75 TFLOP/s`).<br>• **Phase 2 (Max perf):** Custom `gfx1100` Wave32 WMMA fused dequant-GEMM kernel (`v_wmma_f32_16x16x16_bf16`) that dequantizes NVFP4/MXFP8 tiles directly in registers/LDS (eliminating the staging write/read). |
| **3. Custom FlashAttention-2 (Fwd + Bwd)** | Hybrid SWA-1024 (40 passes) + Global 64K (8 passes) with **NoPE + `rel_extent=1024` bias + per-head `attn_sink` + GQA 24:8** | **MUST be custom HIP C++ for `gfx1100` Wave32 WMMA** (cannot use stock FA2 unmodified because of `rel_logits_proj` + `attn_sink`, and `ck_tile` `fmha_bwd` on RDNA3 lacks these custom terms).<br>• **Key optimization:** Split the KV loop into (a) **far tiles (`q_start - k_end >= 1024`)** — pure standard FlashAttention-2 with zero bias reads! and (b) **near band (`0 <= i - j < 1024`)** — adds `rel_logits[h, i, i - j]` in fwd and accumulates `d_rel_logits[h, i, i - j]` in bwd.<br>• **Attention sink:** Init `m_i = sink[h, i]`, `l_i = 1.0` in fwd; compute `d_sink[h, i] = -exp(sink[h, i] - lse[h, i]) * D_i` in bwd.<br>• Tile size for `gfx1100` (64 KB LDS, Wave32): `Br = 64, Bc = 64, D = 128`, 4 waves/WG (128 threads), `v_wmma_f32_16x16x16_bf16`. |
| **4. Fused Elementwise / Structural Ops** | 1. RMSNorm (weighted + unweighted V-norm) fwd/bwd<br>2. L2-Clip + Log-Scale (`tau`) fwd/bwd<br>3. Static & Dynamic 4-tap causal `sconv` fwd/bwd<br>4. SwiGLU with softcaps (`4.0`, `25.0`) fwd/bwd<br>5. Gated Attention Output (`attn_out * act(gate)`) fwd/bwd<br>6. Block AttnRes depth-softmax & Rank-64 Loop Message Gate fwd/bwd<br>7. Top-8 Sigmoid Router + token permute/unpermute (counting sort in LDS) fwd/bwd<br>8. Chunked Softcap-30 Cross-Entropy + Per-Token Logprobs + RL Loss (`ppo`/`cispo`/`dro`/`importance_sampling`) | Straightforward, memory-bandwidth-bound Wave32 HIP kernels (50–120 lines each), compiled ahead-of-time to `.hsaco` or static archive via `amdclang++ --offload-arch=gfx1100 -O3`. |

> [!WARNING]
> **NVFP4 Dequantization Exactness (`hf_quant_config.json`):**
> Inkling 2 Mini uses NVIDIA ModelOpt `NVFP4` (`E2M1` 4-bit floats, `weight_block_shape = [1, 16]`, `F8_E4M3` per-block scale, plus a per-tensor `amax_denominator` / `outer_scale_denominator`). On `gfx1100`, decode each `U8` byte (2 nibbles) via a tiny 16-entry FP16/BF16 LUT in registers/LDS (`{0, 0.5, 1, 1.5, 2, 3, 4, 6}` × sign), multiply by the `E4M3` block scale (also LUT-decoded or bit-shifted to FP32) divided by `outer_scale_denominator`. Verify bit-exact parity against Hugging Face / PyTorch reference dequantization on Layer 0 & Layer 20 before writing any training loop!

---

## 6. Official Tinker `/api/v1/` Wire Protocol in Zig

So that the official Python **`tinker` SDK** (`tinker.ServiceClient(base_url="http://127.0.0.1:8000")`) and **`tinker-cookbook`** work **completely unmodified** against your Zig server, implement these exact endpoints verified from `thinking-machines-lab/tinker`:

```mermaid
sequenceDiagram
    participant PY as Python tinker SDK / cookbook
    participant ZIG as Zig HTTP Server (std.http.Server)
    participant Q as Worker Queue & Future Store
    participant GPU as RX 7900 XTX (HIP + hipBLASLt)

    PY->>ZIG: POST /api/v1/create_session & /api/v1/create_model (LoraConfig)
    ZIG-->>PY: {model_id, lora_config}
    PY->>ZIG: POST /api/v1/forward_backward (Datum[], loss_fn)
    ZIG->>Q: Enqueue Job -> request_id
    ZIG-->>PY: UntypedAPIFuture {request_id}
    loop Poll until ready
        PY->>ZIG: POST /api/v1/retrieve_future {request_id}
        alt Still running on GPU
            ZIG-->>PY: TryAgainResponse {type: "try_again", retry_after_ms: 250}
        else Completed
            GPU-->>Q: ForwardBackwardOutput (loss, logprobs, metrics)
            ZIG-->>PY: ForwardBackwardOutput JSON
        end
    end
    PY->>ZIG: POST /api/v1/optim_step (AdamParams: lr, beta1, beta2, eps)
    ZIG->>Q: CPU AVX2 AdamW -> upload BF16 LoRA -> GPU
    PY->>ZIG: POST /api/v1/save_weights_for_sampler & /api/v1/asample
    ZIG-->>PY: SampleResponse (tokens + top-k logprobs)
```

### Exact Endpoint Checklist (Verified Against `src/tinker/resources/*.py`)

| Endpoint | Purpose in Your Zig Server |
| :--- | :--- |
| `GET /api/v1/healthz` | Return `{"status": "ok"}`. |
| `GET /api/v1/get_server_capabilities` | Advertise `"thinkingmachines/Inkling-2-Mini"` (supported base models, max context `65536`, supported loss fns). |
| `POST /api/v1/create_session` & `/api/v1/session_heartbeat` | Return a UUID `session_id`; keepalive no-op. |
| `POST /api/v1/create_model` | Allocate LoRA adapter slot (respecting `LoraConfig`: `rank`, `seed`, `train_attn`, `train_mlp`, `train_unembed`) and CPU AdamW state; return `UntypedAPIFuture` / `model_id`. |
| `POST /api/v1/get_info` | Return active model metadata & LoRA config. |
| `POST /api/v1/forward_backward` | Accept `ForwardBackwardInput` (`data: Datum[]`, `loss_fn`, `loss_fn_config`). Enqueue GPU job, immediately return `{request_id}`. Support `"cross_entropy"`, `"importance_sampling"`, `"ppo"`, `"cispo"`, `"dro"`, `"gspo"`. Accumulate LoRA grads across microbatches until `optim_step`. |
| `POST /api/v1/optim_step` | Run multithreaded Zig AVX2 FP32 AdamW with per-step `AdamParams` (`learning_rate`, `beta1`, `beta2`, `eps`, `weight_decay`, `grad_clip_norm`), zero grads, async-copy updated BF16 LoRA weights back to GPU. |
| `POST /api/v1/retrieve_future` & `/api/v1/retrieve_futures` | Return completed result JSON or `TryAgainResponse` (`retry_after_ms`) while GPU worker is busy. |
| `POST /api/v1/create_sampling_session` & `/api/v1/save_weights_for_sampler` | Snapshot current LoRA weights into an immutable sampler adapter handle (takes <100 ms in RAM/NVMe!). |
| `POST /api/v1/asample` | Run prefill + autoregressive decode (reusing the resident 17.59 GiB base weights + 2.16 GiB 64K hybrid KV cache + optional `mtp.safetensors` DSpark 8-token speculative drafter!) and return `SampleResponse` with token IDs & logprobs. |
| `POST /api/v1/save_weights` & `/api/v1/load_weights` | Serialize/load LoRA safetensors + optimizer state to SSD/NVMe. |
| `POST /api/v1/telemetry` & `/api/v1/client/config` | Lightweight stub returning `{}` so the official SDK never errors on startup. |

> [!NOTE]
> **Single-GPU Concurrency Model:** Because your RX 7900 XTX is a single GPU, run **one dedicated GPU worker thread** consuming from a thread-safe Zig FIFO queue (`forward_backward`, `optim_step`, `asample`), while `std.http.Server` spawns lightweight worker threads to parse/serialize JSON payloads (`Datum` batches can be a few MB at 64K tokens) and serve `retrieve_future` polls without ever blocking the GPU!

---

## 7. Phased Build & Verification Roadmap

Do **not** try to build the HTTP server, 64K attention, MoE, and backward pass all at once. Build strictly bottom-up with numerical parity gates at every phase:

### Phase 0: Machine Prep & Reference Harness (1–2 days)
1. Install Zig (`0.15+` or latest stable) and ROCm 10.2 dev headers (`sudo amdgpu-install --usecase=rocmdev --no-dkms -y`, or install `amdrocm-core-devel` / `amdrocm-blas-dev` so `/opt/rocm/core-10.2/include/hip/` and `hipblaslt/` exist).
2. Download `thinkingmachines/Inkling-2-Mini` to fast storage (SSD `sdb` or an ext4 partition on `nvme0n1` — **not** the spinning HDD `sda`!).
3. Run a tiny one-off PyTorch/Transformers CPU or short-context script to dump **golden reference tensors** (`T = 128` and `T = 2048` — crossing the `rel_extent = 1024` & `sliding_window = 1024` boundary!) for:
   - Layer 0 (local SWA + static `sconv` + NVFP4 MoE)
   - Layer 5 (global attention + dynamic `sconv` + log scaling)
   - Layer 6 Pass 1 & Pass 2 (rank-64 loop controllers + `middle_cycle_cross_pass_queries`)
   - Layer 20 (MXFP8 MoE)
   - Final logits (after `attn_res.output_query` + `softcap = 30.0`) and cross-entropy loss + LoRA gradients!

### Phase 1: Zig + HIP + `hipBLASLt` Foundation & Safetensors Loader (3–5 days)
- Set up `build.zig` compiling Zig host code + a `kernels/` C++ HIP library via `/opt/rocm/core-10.2/lib/llvm/bin/clang++ --offload-arch=gfx1100 -O3`.
- Implement static VRAM Arena Allocator, pinned host RAM pool, and zero-copy `mmap` safetensors loader.
- Implement NVFP4 (`L0–19`) and MXFP8 (`L20–23`) dequantization kernels and verify max abs error `< 1e-3` against Phase 0 golden weights.

### Phase 2: Exact Inkling 2 Mini Forward Pass (1–2 weeks)
- Implement the ~8 structural forward kernels (`RMSNorm`, `L2Clip+LogScale`, static+dynamic `sconv`, `Block AttnRes`, `MessageGate`, `Top-8 Sigmoid Router + chunked MoE`, `SwiGLU softcap`, `Chunked Softcap-30 CE`).
- Implement **Custom RDNA3 Wave32 WMMA FlashAttention-2 Forward** (SWA-1024 + Global + `rel_extent=1024` bias band + `attn_sink`).
- **Gate:** End-to-end logits match Hugging Face golden reference at `T = 128` and `T = 2048` (`cosine_sim > 0.9995`).

### Phase 3: Manual Checkpointed Backward Pass + LoRA + CPU AVX2 AdamW (2–3 weeks — The Hardest Phase)
- Implement **Custom RDNA3 Wave32 WMMA FlashAttention-2 Backward** (`dQ`, `dK`, `dV`, `d_rel_logits`, `d_sink`) — this is the single highest-skill kernel in the project; test it thoroughly with finite-difference / PyTorch autograd checks on `T = 128, 1024, 2048, 4096` (including crossing `rel_extent = 1024` and `log_scaling_n_floor = 8192`!).
- Implement backward kernels for `sconv` (static & dynamic), `L2Clip`, `Block AttnRes`, `MessageGate` (BPTT across 3 loop passes), chunked MoE (`dX` + LoRA `dA`/`dB`), and chunked softcap-30 CE + Tinker RL losses (`importance_sampling`, `ppo`, `cispo`, `dro`).
- Wire up **async double-buffered pinned-RAM activation checkpointing** (`compute_stream` + `copy_stream` + HIP events).
- Implement multithreaded Zig AVX2 CPU FP32 AdamW.
- **Gate:** All LoRA gradients (`attn`, `moe`, `unembed`) match PyTorch FP32 reference; run a real **64K (`T = 65,536`)** `forward_backward + optim_step` stress test and verify VRAM stays under `22.5 GiB` with zero leaks over 50 steps.

### Phase 4: Fast `sample()` Engine with 64K Hybrid KV Cache (1 week)
- Add paged/ring KV cache (`2.16 GiB` for 64K across 8 global + 40 SWA-1024 passes) + decode-optimized split-KV GQA attention kernel (including `rel_extent=1024` + `attn_sink`).
- *(Optional bonus)* Wire in `mtp.safetensors` (3-layer DSpark drafter, 592 MiB) for 2×–3× faster RL rollout generation!

### Phase 5: Tinker `/api/v1/` Zig HTTP Server & SDK Integration (4–7 days)
- Build the `std.http.Server` router, JSON serde matching `src/tinker/types/*.py`, session/model registry, and future polling (`retrieve_future` / `TryAgainResponse`).
- **Gate:** Point an unmodified **`tinker-cookbook`** SFT and GRPO/PPO script at `base_url="http://127.0.0.1:8000"` and complete a full multi-step 64K training + sampling loop.

### Phase 6: Performance Optimization (Ongoing)
- Replace staging-buffer MoE dequant + `hipBLASLt` with a **fused `gfx1100` WMMA NVFP4/MXFP8 grouped-GEMM kernel** (cuts MoE memory traffic by 3×–4×).
- Profile with `rocprofv3` (`rocprofiler-sdk`, already installed in `/opt/rocm/core-10.2/`) to verify `copy_stream` DMA fully overlaps `compute_stream` and check WMMA ALU utilization.

---

## 8. Key Risks & Pragmatic Shortcuts

| Risk | Mitigation |
| :--- | :--- |
| **Writing `gfx1100` FlashAttention-2 Backward from scratch is subtle** (register pressure, LDS bank conflicts, Wave32 WMMA fragments, `d_rel_logits` atomic/scatter on the 1024 diagonal band). | Start with a **correctness-first** tiled HIP kernel (smaller tiles, FP32 accum, verified against PyTorch) for SWA-1024 and Global, then optimize with WMMA + double-buffered LDS. Remember `d_rel_logits` only touches the `1024`-wide diagonal band (≤ 1.6% of tiles at 64K), so keep the far-tile inner loop completely clean! |
| **24 GiB VRAM ceiling if you want LoRA `rank=32` or `rank=64` on MoE.** | Either (a) keep `rank=16` on MoE + `rank=32/64` on Attention/Unembed, (b) repack L20–23 MXFP8 → NVFP4 (`+1.95 GiB` headroom) + put `embed.weight` on CPU (`+0.86 GiB`), or (c) stream MoE LoRA grads per layer to CPU (`+1.5 GiB`). |
| **PCIe 3.0 x16 limit on Comet Lake CPU.** | Keep base weights resident in VRAM and only stream checkpoints (24 ms/layer) and LoRA updates (once per `optim_step`). Never stream base weights during `sample()` decode. |
| **Spinning HDD (`sda`) I/O bottleneck.** | Put model weights and checkpoint storage on `sdb` (SATA SSD) or shrink/mount `nvme0n1` (2TB WD_BLACK SN7100) for Linux ext4. |
