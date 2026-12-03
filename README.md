# Tinkling

Native **Zig + hand-tuned RDNA3 HIP (`gfx1100`)** inference, RL, and post-training server for Thinking Machines Lab's **26.4B `TML-d24-varloop-research`** (Inkling-2 / VarLoop `P=3`, 128-expert NVFP4/MXFP8 MoE, bundled DSpark speculator) on a **single 24 GiB AMD RX 7900 XTX**.

---

## 1. What It Is

- **Single binary, zero Python/PyTorch in the server:** Pure Zig `0.17` runtime + custom RDNA3 HIP kernels compiled via `hipRTC`.
- **Runs a 26.4B MoE VarLoop (`48` layer visits) model on one 24 GiB GPU:** Resident weights take `~16.2 GiB`; all inference, RL, and training stays under **`22.5 GiB` VRAM**.
- **Drop-in backend for 3 ecosystems:** Official **Tinker API v1 + `tinker-cookbook`**, **OpenAI** (`/v1/chat/completions`), and **Anthropic** (`/v1/messages`).
- **End-to-end up to 128K context:** Exact 128K inference (NIAH verified) **and** 128K `P=3` training on a single 24 GiB card.

---

## 2. Performance (AMD RX 7900 XTX 24 GiB, Real `TML-d24-varloop-research` Weights)

### Inference, RL & Training Headline Numbers

| Workload | Metric | Baseline | Current (`main`) | Gain | Server VRAM |
|---|---|---:|---:|---:|---:|
| **Decode (`T=1`, non-spec)** | Throughput | `2.28 tok/s` | **`81.51 tok/s`** (`12.27 ms/tok`) | **`35.7×`** | `20.67 GiB` |
| **Decode (DSpark lossless)** | Raw throughput | `44.76 tok/s` | **`112.8–113.2 tok/s`** (`2.58 tok/step`) | **`2.52×`** | `20.67 GiB` |
| **Live HTTP SSE (short)** | OpenAI / Anthropic | — | **`142.1 / 145.6 tok/s`** (`60 / 56 ms` TTFT) | — | `20.67 GiB` |
| **Live AIME 2025 Stream** | Reasoning TPS / TTFT | `51.0 tok/s` | **`108.6–117.5 tok/s`** (`75–84 ms` TTFT) | **`2.2×`** | `20.67 GiB` |
| **Agentic Multi-Turn TTFT** | Cold / 3-Tier Cached | `389 / 283 ms` | **`113.8 / 71.0 ms`** (`63–67 ms/turn`) | **`3.4× / 4.0×`** | `20.67 GiB` |
| **E2E RL Step** | GRPO `G=4` + Fwd + ELM | `4,463 ms` | **`722.3 ms`** (`GRPO G=4 = 395.4 ms`) | **`6.18×`** | `20.67 GiB` |
| **Forward-Only (`T=128`)** | `/api/v1/forward` | — | **`93.5 ms`** (`1,369 tok/s`) | — | `20.67 GiB` |
| **Forward+Backward (`T=128`)** | ELM `P=3` step | — | **`233.2 ms`** (`549 tok/s`) | — | `20.67 GiB` |
| **12K `P=3` Training** | `48` visits Fwd+Bwd | `20.20 s` (`608 tok/s`) | **`6.48–6.54 s`** (`1,879–1,896 tok/s`) | **`3.09×`** | `20.67 GiB` |
| **64K Decode Attention** | `48` visits projected | `122.94 ms` | **`3.14 ms`** | **`39.2×`** | `19.83 GiB` |

### Hardware & Roofline Utilization (RX 7900 XTX: `960 GB/s`, `122 TFLOP/s` BF16)

| Kernel / Subsystem | Achieved | Hardware Roofline % | Technique |
|---|---:|---:|---|
| **64K Split-K FlashDecoding** | `~845 GB/s` | **`~88%`** of `960 GB/s` | GQA 3:1 Split-K + vectorized BF16x8 loads |
| **End-to-End `T=1` Decode** | `438.5 GB/s` | **`45.7%`** of `960 GB/s` | 2-slot HIP Graph + selective 8-expert GEMV + online LM head |
| **128-Expert NVFP4/MXFP8 MoE** | `62.0 TFLOP/s` | **`50.9%`** of `122 TFLOP/s` | Custom RDNA3 WMMA GEMM v3 (`192`-WG Stream-K) + LUT dequant |
| **Global FlashAttention-2** | `52.1 TFLOP/s` | **`42.7%`** of `122 TFLOP/s` | Wave32 WMMA + Toeplitz `rel_bias` + phase-split Bwd |

### Context Length Scaling (Exact Inference & `P=3` Training)

| Context | Inference (Exact NIAH) | Prefill Speed | Inf. VRAM | `P=3` Training (`FwdBwd` / `Fwd`) | Train VRAM | KV / Activation Strategy |
|---|---|---:|---:|---|---:|---|
| **1.5K** | PASS (`31415`) | `601 tok/s` | `20.56 GiB` | — | — | On-GPU VRAM + DSpark |
| **12K** | PASS | `1,630 tok/s` | `20.67 GiB` | **`1,879 tok/s`** (`6.54 s`) | `20.67 GiB` | In-arena activation cache |
| **16K** | PASS | `1,385 tok/s` | `20.85 GiB` | `237.8 / 1,312 tok/s` (`loss ↓`) | `20.36 GiB` | Tiled `long_seq_train` |
| **32K** | PASS (`91537`) | `1,395 tok/s` | `21.75 GiB` | `281.0 / 1,835 tok/s` (`loss ↓`) | `20.73 GiB` | On-GPU VRAM / Tiled RAM |
| **64K** | PASS (`58319`) | `1,055 tok/s` | `19.84 GiB` | Supported | `< 21 GiB` | 8-slot Pinned-DDR4 + 2× Async Staging |
| **128K** | **PASS (`73942`)** | **`1,010–1,326 tok/s`** | **`20.50 GiB`** | **`237.3 / 1,521 tok/s`** (`loss ↓`) | **`20.44 GiB`** | 8-slot Pinned-DDR4 + OOM-safe NVMe spill |

### 18-Round Autoresearch Optimization Climb

```mermaid
xychart-beta
    title "Autoresearch Composite Score (Rounds 9 to 18, Baseline = 100)"
    x-axis ["R9", "R10", "R11", "R12", "R13", "R14", "R15", "R16", "R17", "128K", "R18"]
    y-axis "Score" 95 --> 200
    line [101.6, 130.7, 151.5, 156.3, 168.8, 171.7, 177.5, 180.5, 183.9, 189.1, 189.5]
```

```mermaid
xychart-beta
    title "End-to-End RL Step Latency Drop (ms, Lower is Better)"
    x-axis ["R8 Base", "R9", "R11", "R13", "R14", "R15", "R17", "R18"]
    y-axis "Latency (ms)" 0 --> 4600
    bar [4463, 1945, 1157, 933, 865, 779, 753, 722]
```

---

## 3. API Completeness

### Tinker API v1 (Drop-In with Official `tinker` SDK & `tinker-cookbook`)

| Surface | Status | Details |
|---|---|---|
| **Session & Lifecycle** | Complete | `/healthz`, `/get_server_capabilities`, `/client/config`, `/create_session`, `/session_heartbeat`, `/create_model`, `/get_info` |
| **Async Futures** | Complete | Non-blocking job queue + `/retrieve_future` (`TryAgainResponse` cursor polling) |
| **Training & Losses** | Complete | `/forward`, `/forward_backward` — signed-weight `cross_entropy` (DPO), `importance_sampling`, `ppo`, `cispo`, `dr_grpo` |
| **Optimizers** | Complete | `/optim_step` — `AdamW` (ELM) and 5-step Newton-Schulz `Muon` (CSPD) |
| **Sampling & Snapshots** | Complete | `/asample` (batched `G=4` HIP Graph, DSpark, LoopCD), `/save_weights`, `/load_weights`, immutable `/save_weights_for_sampler` |
| **Memory Composition** | Complete | `/memories/retrieve`, `/memories/compose` (Intel UHD 630 Vulkan iGPU / AVX2 cosine retrieval) |

### OpenAI & Anthropic Inference APIs

| Feature | OpenAI (`/v1/models`, `/v1/chat/completions`) | Anthropic (`/v1/messages`) | Verified |
|---|---|---|---|
| **Live SSE Streaming** | `stream: true` (`142.1 tok/s`, `60 ms` TTFT) | `stream: true` (`145.6 tok/s`, `56 ms` TTFT) | PASS |
| **Thinking / Reasoning** | `reasoning_effort` (`none`/`low`/`medium`/`high`) | `thinking: {type: "enabled", budget_tokens}` | PASS |
| **Tool / Function Calling** | `tools`, `tool_choice`, `tool_calls` (multi-turn) | `tools`, `tool_use`, `tool_result` (multi-turn) | PASS (4/4 BFCL v4) |
| **Structured Outputs** | `response_format: {type: "json_schema"}` | `output_config: {format: {type: "json_schema"}}` | PASS |
| **Grammar Constraints** | `guided_regex` FSM token masking | Supported via shared grammar engine | PASS |
| **3-Tier Prefix KV Cache** | `prompt_tokens_details.cached_tokens` | `cache_read_input_tokens` (`VRAM → DDR4 → SSD`) | PASS (`709` hits, `63 ms`) |
| **Competition Math** | AIME 2025 I #1 (`70`), II #1 JSON (`468`) | AIME 2025 II #2 (`49`) | **3/3 AIME 2025 PASS** |

---

## 4. `tinker-cookbook` Full Reproductions (5/5 Verified Learning)

All 5 recipes ran **unmodified official `tinker-cookbook` code** directly against `inkling-tinker-server` on real `TML-d24-varloop-research` weights (`< 21 GiB` VRAM, `< 10 GiB` RAM):

| # | Recipe (`tinker-cookbook`) | Scale | Wall Time | Start → End Metric | Learned |
|---:|---|---|---:|---|---|
| **1** | **Chat SFT** (`supervised.train`) | `128` convs, `84` steps (`3` ep) | `196 s` | Held-out `test/nll`: **`0.3654 → 0.2703`** (`-26.0%`, monotonic) | **YES** |
| **2** | **Prompt Distillation** (`recipes/prompt_distillation`) | `32` train / `16` unseen, `64` steps | `149 s` | Unseen compliance (NO sys prompt): **`0/16 → 16/16` (`100%`)** | **YES** |
| **3** | **Preference DPO** (`preference.train_dpo`) | `32` steps (`8` ep, `beta=0.1`) | `239 s` | Loss **`0.665 → 0.010`**, margin **`+0.06 → +4.97`**, acc **`75% → 100%`** | **YES** |
| **4** | **Online Math GRPO** (`recipes/math_rl`) | `30` steps (`480` rollouts, `G=4`) | `305 s` | Reward **`0.868 → 1.000`**, accuracy **`87.5% → 100%`** (`26` straight 100%) | **YES** |
| **5** | **Multi-Turn Agentic RL** (`guess_number`) | `20` steps (`320` episodes, `G=4`) | `802 s` | Reward **`+0.812 → +0.875`** (end `+0.938`), turns **`9.02 → 8.59`** | **YES** |

```mermaid
xychart-beta
    title "Recipe 1: Chat SFT Held-Out test/nll (Monotonic Drop Across 84 Steps)"
    x-axis ["Step 1", "Step 15", "Step 29", "Step 43", "Step 57", "Step 71"]
    y-axis "Held-Out NLL" 0.25 --> 0.38
    line [0.3654, 0.3245, 0.2980, 0.2839, 0.2766, 0.2703]
```

```mermaid
xychart-beta
    title "Recipe 3: DPO Preference Margin (Chosen vs Rejected Log-Odds)"
    x-axis ["Step 1", "Step 5", "Step 9", "Step 17", "Step 25", "Step 32"]
    y-axis "DPO Margin" 0 --> 5.2
    bar [0.06, 0.59, 0.68, 1.62, 3.19, 4.97]
```

Full curves and sample outputs in [docs/COOKBOOK_RESULTS.md](docs/COOKBOOK_RESULTS.md).

---

## 5. Why Not LoRA?

Tinkling maps Tinker's `create_lora_training_client(rank=K)` to **ELM (Episodic Learning Memory, AdamW)** and **CSPD (Context-Specific Prompt Distillation, Muon + optional pinned SWA prefix)** soft prompts instead of LoRA. On a **26.4B quantized MoE-128 VarLoop** model on a **single 24 GiB GPU**, soft prompts beat LoRA on every system axis:

| Dimension | LoRA on 26.4B NVFP4/MXFP8 MoE-128 | Tinkling ELM / CSPD Soft Prompts |
|---|---|---|
| **VRAM Overhead** | High: adapters + FP32 Adam states across `24 × (attn + 128 experts)` blow past `22.5 GiB` | **Negligible:** `180 KiB` (`K=20`) to `2.3 MiB` (`K=256`) — fits easily in `< 20.7 GiB` |
| **Inference Speed Penalty** | Adds `A·B` GEMM overhead per layer/visit (`48` visits) or forces weight dequant + merge | **Zero decode overhead:** soft prompt prefills once into KV (pinned in SWA); `T=1`/`B=4` runs at full speed |
| **DSpark Speculator Stability** | LoRA mutates every layer's weights → frozen drafter acceptance decays during RL | **Frozen base weights:** hidden-state manifold stays aligned, keeping bundled DSpark fast & lossless during RL |
| **RL Sampler Snapshots** | Copying/merging multi-hundred-MB LoRA weights stalls async RL rollouts | **`~6 ms` immutable snapshots:** instant `save_weights_for_sampler` every RL step |
| **Multi-Task Composition** | Merging multiple LoRAs causes weight interference and requires recomputation | **Zero-conflict composition:** concatenate/retrieve modular memories via `/memories/compose` |
| **Expressiveness in VarLoop** | — | Verified sufficient for SFT (`-26%` NLL), Distillation (`100%` unseen), DPO (`100%`), GRPO (`100%`), & Multi-Turn RL |

---

## Quick Start

```bash
# 1. Build (Zig 0.17.1 + ROCm)
zig build -Doptimize=ReleaseFast
zig build ar-bins -Doptimize=ReleaseFast

# 2. Launch server (Tinker v1 + OpenAI + Anthropic on one port)
./zig-out/bin/inkling-tinker-server --host 127.0.0.1 --port 8080 \
  --model-dir ~/.cache/huggingface/hub/models--thinkingmachines--TML-d24-varloop-research/snapshots/<rev>

# 3. Verify everything
./.auto/checks.sh                                       # 11 FP64 guards + 5 Zig suites + 32K NIAH & 32K P=3 train
python3 tests/test_agentic_evals.py --url http://127.0.0.1:8080   # 12/12 OpenAI/Anthropic + BFCL v4 + 3/3 AIME 2025
python3 tests/reproduce_cookbook_recipes.py --full      # 5/5 full tinker-cookbook runs (using cookbook venv)
```

### Docs
- [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) — System diagram, VarLoop `P=3`, 128K KV staging & OOM-safe training, RDNA3 kernels
- [docs/BENCHMARKS.md](docs/BENCHMARKS.md) — Full 18-round leaderboard, 1.5K–128K scaling, 12/12 evals, 11 FP64 oracle guards
- [docs/COOKBOOK_RESULTS.md](docs/COOKBOOK_RESULTS.md) — Complete step-by-step trajectories for all 5 `tinker-cookbook` recipes
