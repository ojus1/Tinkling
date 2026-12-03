# Tinkling Engine Architecture

**Tinkling** (`inkling-tinker-zig`) is a zero-dependency **Zig 0.17 + hand-tuned RDNA3 HIP (`gfx1100`)** inference, post-training, and serving engine built specifically for Thinking Machines Lab's **Inkling-2 / VarLoop** architecture (`thinkingmachines/TML-d24-varloop-research`, 26.4B parameters) on a **single 24 GiB consumer AMD RX 7900 XTX**.

---

## 1. System Architecture

```mermaid
flowchart TB
    subgraph Clients["Drop-In Clients"]
        SDK["Official Tinker Python SDK & tinker-cookbook\n(SFT / Prompt Distill / DPO / GRPO / Multi-Turn RL)"]
        OAI["OpenAI Clients\n(/v1/models, /v1/chat/completions, SSE, tools, json_schema, regex)"]
        ANTH["Anthropic Clients\n(/v1/messages, SSE, thinking, tool_use, output_config)"]
    end

    subgraph Server["Native Zig HTTP/1.1 + Async Scheduler (src/server/, src/main.zig)"]
        ROUTER["Router + BPE Tokenizer + Grammar/JSON-Schema FSM"]
        SCHED["Async Job Queue & Future Store\n(TryAgainResponse polling, immutable sampler snapshots)"]
        PCACHE["3-Tier Multi-Turn Prefix KV Cache\n(Tier-0 VRAM -> Tier-1 Pinned DDR4 -> Tier-2 NVMe SSD)"]
    end

    subgraph Engine["Inkling2Engine + RDNA3 HIP Runtime (src/model/, src/kernels/, kernels/)"]
        EXEC["VarLoop P=3 Executor (48 layer visits)\nBlockAttnRes + Rank-64 MessageGate + ShortConv"]
        DSPARK["Bundled DSpark Speculator (mtp.safetensors)\n3-layer W8A16 Draft + Exact BF16 Markov RNN + B=4 Verify Graph"]
        MOE["128-Expert Sparse MoE (NVFP4 + MXFP8)\nSelective T=1 / Dedup B=4 / 64B-sector WMMA Small-Batch / 12K-128K Chunked"]
        FA2["RDNA3 WMMA FlashAttention-2 + Split-K FlashDecoding\nGlobal + Wrapped SWA-1024 + Pinned Prefix + Fused Rel-Bias & Sink"]
        LONG["128K Engine\nExact 8-Slot Pinned-DDR4 Double-Buffered KV Staging\n+ Tiled P=3 Training (OOM-Safe Auto NVMe h_slots Spill)"]
        ADAPT["ELM & CSPD Soft-Prompt Adapters\nAdamW + Muon (NS5) + 3-Tier Memory Composition (Vulkan iGPU / AVX2)"]
    end

    SDK --> ROUTER
    OAI --> ROUTER
    ANTH --> ROUTER
    ROUTER --> SCHED
    SCHED --> PCACHE
    SCHED --> EXEC
    EXEC --> DSPARK
    EXEC --> MOE
    EXEC --> FA2
    EXEC --> LONG
    EXEC --> ADAPT
```

---

## 2. Model Architecture Supported (`TML-d24-varloop-research`)

| Component | Specification |
|---|---|
| **Total Parameters** | **26.4B** (`~16.2 GiB` quantized resident in VRAM, `~5.38 GB` active per token) |
| **Layer Structure** | 24 physical layers: **Prelude** (`0..4`), **Looped Core** (`4..20`, repeated `P = 3` passes), **Coda** (`20..24`) = **48 layer visits** |
| **Attention** | Hybrid **4 Global** + **20 SWA-1024** (`H_q = 24`, `H_kv = 8`, `D_h = 128`, GQA 3:1), fused low-rank relative positional bias (`d_rel = 16`, `rel_extent = 1024`), learned attention sinks, optional pinned soft-prompt prefix |
| **Residual & Recurrence** | `BlockAttnRes` (`n_layers_per_attn_res_block = 6`), per-visit Rank-64 `MessageGate`, causal depthwise `ShortConv` (`K = 4`) on `K`, `V`, attention output, and MLP output |
| **MoE FFN** | **128 experts**, Top-8 routing with sigmoid bias & `route_scale`, softcapped SwiGLU (`gate_cap = 4.0`, `up_cap = 25.0`), mixed **NVFP4 (`E2M1` + `E4M3` block-16 scales)** and **MXFP8 (`E4M3` + `UE8M0` `[1, 32]` OCP scales)** |
| **LM Head** | `V = 201,024`, `final_logit_softcapping = 30.0`, chunked fused softcap-30 cross-entropy & online FP64-LSE sampler |
| **Bundled Speculator** | `mtp.safetensors` (`636 MiB` BF16 → compressed to W8A16 INT8 draft + exact BF16 Markov RNN): 3 dense transformer layers tapping target visits `[5, 23, 41, 48]`, `block_size = 8`, `gamma = 3` lossless rejection/greedy verification |

---

## 3. Key Engineering Design Choices

### 3a. Memory Budget on a Single 24 GiB RX 7900 XTX (`< 22.5 GiB` Hard Ceiling)
- **Frozen base weights:** `~16.2 GiB` VRAM (NVFP4/MXFP8 experts + BF16 attention/norms/LM head + W8A16 DSpark).
- **Zero-fragmentation `VramArena`:** Fixed `1.5 GiB` bump allocator with `head_mark` / `step_mark` resets — eliminates `hipMalloc`/`hipFree` jitter during serving and training.
- **Exact 128K Inference without `loop_share_cache` quality loss:** `TML-d24-varloop-research` natively uses 8 distinct non-shared global KV slots (`4.00 GiB` at 128K). Above `48K` (`1.56 GiB` threshold), [kv_cache.zig](../src/model/kv_cache.zig) automatically stores all 8 global KV slots in **pinned DDR4** and keeps **2 × 512 MiB double-buffered GPU staging slots**, asynchronously prefetching the next global visit on `copy_stream` overlapped behind the 5 preceding SWA+MoE layers — achieving **exact 128K retrieval at `20.5–21.7 GiB` server VRAM**.
- **OOM-Safe 128K `P=3` Training:** For `T > 12,288`, [long_seq_train.zig](../src/model/long_seq_train.zig) executes exact chunked `T_chunk = 2048` forward & reverse-mode passes with dynamic exact block sizing (`4` block boundaries) and atomic-free FP32 chunked FA2 backward kernels. A `/proc/meminfo` (`MemAvailable`) pre-flight guard reserves at least **18 GiB** of untouched host RAM for the OS/desktop, automatically spilling forward `h_slots` (`~28 GiB` at 128K) to an unlinked temp file via chunked `pread`/`pwrite` + `POSIX_FADV_DONTNEED`.

### 3b. Hand-Tuned RDNA3 (`gfx1100`) HIP Kernels
- **Custom RDNA3 WMMA GEMM Suite v3** ([hipblaslt.zig](../src/rocm/hipblaslt.zig)): 192-WG Stream-K, XOR-swizzled LDS, `4×8` / `4×4` / `3×4` Wave32 WMMA tiles for BF16 & FP32 outputs, paired with canonical-aligned `hipBLASLt` heuristics (zero autotune stalls on arbitrary Zipfian MoE counts).
- **HIP-Graphed Decode, Verify & Batched GRPO** ([attn_ops.hip](../kernels/attn_ops.hip)):
  - Full `T = 1` decode (both greedy and GPU Gumbel-Max stochastic with exact FP64-LSE logprobs) runs inside a 2-slot captured HIP Graph (`~81.5 tok/s`).
  - Batched `B = 4` DSpark verification and GRPO group rollouts share the prompt prefix KV, deduplicate active experts across the batch (`moe_router_topk_dedup_b`), run 1-wave 3-row `AttnIn` + 4-WG/CU `W13`/`W2`, and fuse the `201,024`-vocab LM head with online softcap-30 + FP64-LSE sampling (`0` `[B, V]` logits VRAM round-trip!).
- **Lossless DSpark Speculative Decoding** ([dspark.hip](../kernels/dspark.hip), [dspark.zig](../src/model/dspark.zig)): W8A16 INT8 3-layer draft transformer + exact BF16 Markov RNN with Cauchy-Schwarz pruning (`~1.4 ms` propose) + graphed `B = 4` parallel verification (`~2.58` accepted tokens/step, 100% lossless token & logprob parity).
- **3-Tier Multi-Turn Prefix KV Cache** ([prefix_kv_cache.zig](../src/model/prefix_kv_cache.zig)): Longest-common-prefix matching across OpenAI/Anthropic/Tinker turns with Tier-0 VRAM, Tier-1 pinned DDR4 (`async SDMA`), and Tier-2 NVMe spill (`cached_TTFT = 71 ms`).

### 3c. End-to-End Tinker API v1 & Post-Training Compatibility
- Implements `/api/v1/create_session`, `/session_heartbeat`, `/create_model`, `/get_info`, `/forward`, `/forward_backward`, `/optim_step`, `/asample`, `/save_weights`, `/load_weights`, `/save_weights_for_sampler` (immutable weight snapshots), `/retrieve_future` (`TryAgainResponse`), and `/memories/{retrieve,compose}`.
- Supports **ELM** (Episodic Learning Memory, `AdamW`) and **CSPD** (Context-Specific Prompt Distillation, `Muon` with 5-step Newton-Schulz orthogonalization + optional pinned SWA prefix), signed-weight CE (DPO), `importance_sampling`, `ppo`, `cispo`, and `dr_grpo` losses — running official `tinker-cookbook` recipes unmodified!

---

## 4. Repository Layout

```text
├── build.zig                    # Zig 0.17 build graph (server, ar-bins, 5 GPU/server test suites)
├── kernels/                     # Hand-tuned RDNA3 (gfx1100) HIP kernels compiled via hipRTC
│   ├── attn_ops.hip             # T=1 & B<=4 decode/verify/GRPO, small-batch MoE, online LM head, SConv
│   ├── dspark.hip               # W8A16 3-layer draft transformer + exact BF16 Markov RNN
│   ├── flash_attn_inkling.hip   # RDNA3 WMMA FA2 fwd/bwd, chunked 128K FA2, Split-K FlashDecoding
│   ├── loop_res.hip             # Exact-FP32 BlockAttnRes + deterministic Split-D Rank-64 MessageGate
│   ├── loss_optim.hip           # Softcap-30 signed CE, PPO/GRPO/IS/CISPO losses, AdamW & Muon NS5
│   └── moe_quant.hip            # NVFP4/MXFP8 LUT dequant, softcapped SwiGLU, chunked MoE routing
├── src/
│   ├── main.zig                 # CLI entrypoint + Tinker/OpenAI/Anthropic server runtime
│   ├── rocm/                    # Raw HIP, hipRTC (disk HSACO cache), custom WMMA + hipBLASLt, TierCache
│   ├── kernels/                 # Zig typed GPU kernel launchers (attn.zig, moe_loss.zig)
│   ├── hetero/                  # Intel UHD 630 Vulkan 1.4 iGPU + AVX2 memory retrieval fallback
│   ├── model/                   # Inkling2Engine, HybridKvCache, PrefixKvCache, DSpark, long_seq_train, grammar
│   └── server/                  # HTTP/1.1 SSE server, Tinker API v1 scheduler, OpenAI/Anthropic chat_api, BPE
├── tests/
│   ├── guards_oracle.zig        # 11 independent FP64 CPU-reference GPU oracle guards
│   ├── verify_math_ref.py       # 6 pure-Python/NumPy FP64 mathematical reference suites
│   ├── test_agentic_evals.py    # 12/12 OpenAI/Anthropic + grammar + BFCL v4 + 3/3 AIME 2025 evals
│   ├── test_long_context.py     # 32K swarm gate (--mode swarm32k) & 128K full gate (--mode full128k)
│   ├── reproduce_cookbook_recipes.py # 5 authentic tinker-cookbook end-to-end recipes
│   └── test_{rocm,attn,moe_loss,model_hetero,tinker_e2e}.*
└── docs/                        # Architecture, benchmarks, cookbook results & verification reports
```
