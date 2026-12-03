# Tinkling (`inkling-tinker-zig`)

**A zero-dependency Zig + hand-tuned RDNA3 HIP (`gfx1100`) inference, RL, and post-training server for Thinking Machines Lab's 26.4B `Inkling-2 / VarLoop` (`TML-d24-varloop-research`) on a single 24 GiB consumer AMD RX 7900 XTX.**

Drop-in compatible with the **official Tinker API v1 Python SDK & `tinker-cookbook`**, **OpenAI (`/v1/chat/completions`)**, and **Anthropic (`/v1/messages`)** — delivering **113–145 tok/s** lossless speculative decoding, **71 ms** cached multi-turn TTFT, **722 ms** end-to-end GRPO+SFT RL steps, and **exact 128K inference + 128K `P=3` training** all under `22.5 GiB` VRAM.

---

## Core Highlights & USPs

- **Drop-In End-to-End Tinker API v1 & `tinker-cookbook` Compatibility**
  - Runs the **unmodified official `tinker` SDK and `tinker-cookbook`** out of the box: full async `TryAgainResponse` futures, `forward`, `forward_backward` (signed-weight CE/DPO, `importance_sampling`, `ppo`, `cispo`, `dr_grpo`), `optim_step` (`AdamW` + 5-step Newton-Schulz `Muon`), `asample`, immutable `save_weights_for_sampler` snapshots, and ELM / CSPD soft-prompt adapters.
  - Verified on **5/5 full end-to-end `tinker-cookbook` recipes** (Chat SFT, Prompt Distillation `0/16 → 16/16` unseen compliance, DPO `75% → 100%`, Online Math GRPO `87.5% → 100%`, and Multi-Turn `guess_number` RL).
- **Dual OpenAI + Anthropic Serving with Structured Outputs, Tool Calling & Grammar**
  - Native `/v1/models`, `/v1/chat/completions`, and `/v1/messages` with live SSE streaming, thinking/reasoning blocks, native function/tool calling, and constrained decoding (`json_schema`, Anthropic `output_config`, `guided_regex`).
  - **12/12 passing** on [test_agentic_evals.py](tests/test_agentic_evals.py) (BFCL v4 simple/multiple/multi-turn/abstention + **3/3 authentic AIME 2025** competition math problems at `108–118 tok/s`).
- **Exact 128K Context Inference AND 128K `P=3` Training on a Single 24 GiB GPU**
  - **128K Exact NIAH (`T = 130,552`):** Exact needle retrieval buried >120K tokens deep in **`20.5–21.7 GiB` server VRAM** via exact 8-slot non-shared Pinned-DDR4 Global KV offload with double-buffered async GPU staging overlapped behind SWA+MoE layers.
  - **128K `P=3` Real-Weight Training (`T = 131,072`, 48 layer visits):** Full tiled forward+backward + `optim_step` verified decreasing loss in **`20.44 GiB` VRAM** with a built-in `/proc/meminfo` OOM guard and automatic chunked NVMe `h_slots` spill reserving `>= 18 GiB` host RAM headroom.
- **Lossless Bundled DSpark Speculative Decoding (`mtp.safetensors`)**
  - Runs the checkpoint's bundled 3-layer DSpark speculator (`W8A16` INT8 draft + exact BF16 Markov RNN with Cauchy-Schwarz pruning + HIP-Graphed `B=4` parallel verification) at **`112.8–113.2 tok/s` raw** and **`109–145 tok/s` live HTTP SSE** (`49×` faster than initial `2.28 tok/s` bring-up) with strict lossless token & logprob parity.
- **3-Tier Multi-Turn Prefix KV Cache (`VRAM ↔ Pinned DDR4 ↔ NVMe SSD`)**
  - Longest-common-prefix KV + async SDMA ShortConv reuse across OpenAI, Anthropic, and Tinker turns cuts multi-turn TTFT from `389 ms → 71 ms` (`63–67 ms` per agentic tool turn).
- **Zero-Dependency Native Zig + Hand-Tuned RDNA3 (`gfx1100`) Kernels**
  - No PyTorch, no Python runtime in the server, no vLLM: single compiled Zig binary with custom RDNA3 Wave32 WMMA GEMM v3 (`192`-WG Stream-K), WMMA FlashAttention-2 + chunked 128K backward, Split-K FlashDecoding (`3.14 ms` @ 64K = `88%` of 960 GB/s), HIP-Graphed `T=1` & `B=4` decode/GRPO, and direct NVFP4/MXFP8 MoE kernels.
- **Ironclad Numerical & Anti-Hack Verification**
  - Gated by **11 independent FP64 GPU oracle guards** ([guards_oracle.zig](tests/guards_oracle.zig)), 6 NumPy FP64 math reference suites, 5 Zig GPU/server suites, real-weight `32K` swarm gate, and full-length `128K` verification.

---

## Verified Headline Benchmarks (`TML-d24-varloop-research`, RX 7900 XTX 24 GiB)

| Metric | Initial Baseline | Current (`main`) | Speedup | Peak Server VRAM |
|---|---:|---:|---:|---:|
| **`T=1` Non-Speculative Decode** | `2.28 tok/s` | **`81.51 tok/s`** (`12.27 ms/tok`) | **`35.7×`** | `20.67 GiB` |
| **Lossless DSpark Decode (raw)** | `44.76 tok/s` (R9) | **`112.8–113.2 tok/s`** (`2.58 tok/step`) | **`2.52×`** (`49.5×` vs T=1) | `20.67 GiB` |
| **Live OpenAI / Anthropic SSE Stream** | — | **`142.1–145.6 tok/s`** (`56–60 ms` TTFT) | — | `20.67 GiB` |
| **Live AIME 2025 Reasoning Stream** | `51.00 tok/s` (R9) | **`108.6–117.5 tok/s`** (`75–84 ms` TTFT) | **`2.1×–2.3×`** | `20.67 GiB` |
| **Multi-Turn Cold / Cached TTFT** | `389 / 283 ms` | **`113.8 / 71.0 ms`** (`709` cache hits) | **`3.4× / 4.0×`** | `20.67 GiB` |
| **E2E RL Step (`GRPO G=4 + FwdOnly + ELM`)** | `4,463 ms` | **`722.3 ms`** (`GRPO G=4 = 395.4 ms`) | **`6.18×`** | `20.67 GiB` |
| **64K Decode Attention (`48` visits)** | `122.94 ms` | **`3.14 ms`** (`88%` of 960 GB/s) | **`39.2×`** | `19.83 GiB` |
| **12K `P=3` Training (`48` visits)** | `20.20 s` (`608 tok/s`) | **`6.48–6.54 s`** (`1,879–1,896 tok/s`) | **`3.09×`** | `20.67 GiB` |
| **128K Exact NIAH (`T = 130,552`)** | OOM / unsupported | **Exact (`73942`), `1,010–1,326 tok/s` prefill** | Unlocked | **`20.50 GiB`** |
| **128K `P=3` Training (`T = 131,072`)** | OOM / unsupported | **`237.3 tok/s` FwdBwd, `1,521 tok/s` Fwd** | Unlocked | **`20.44 GiB`** |

See **[docs/BENCHMARKS.md](docs/BENCHMARKS.md)** for the full 18-round optimization progression, 1.5K–128K NIAH & training tables, and 12/12 agentic & AIME 2025 results.

---

## End-to-End `tinker-cookbook` Reproductions (5/5 Full Runs)

| Recipe | Official `tinker-cookbook` Module | Scale | Wall Time | Verified Learning Result |
|---|---|---|---:|---|
| **1. Chat SFT** | `tinker_cookbook.supervised.train` | `128` convs, `84` steps (`3` epochs) | `196.0 s` | Held-out `test/nll`: **`0.3654 → 0.2703`** (`-26.0%`, monotonic!) |
| **2. Prompt Distillation** | `recipes/prompt_distillation` | `32` train / `16` unseen eval, `64` steps | `148.7 s` | Unseen compliance (NO sys prompt): **`0/16 → 16/16` (`100%`)** |
| **3. Preference DPO** | `tinker_cookbook.preference.train_dpo` | `32` steps (`8` epochs, `beta = 0.1`) | `238.6 s` | Loss **`0.6653 → 0.0099`**, margin **`+0.06 → +4.97`**, acc **`75% → 100%`** |
| **4. Online Math GRPO** | `recipes/math_rl/arithmetic_env.py` | `30` steps (`480` on-policy rollouts) | `305.3 s` | Reward **`0.868 → 1.000`**, accuracy **`87.5% → 100.0%`** (`26` straight 100%) |
| **5. Multi-Turn Agentic RL** | `recipes/multiplayer_rl/guess_number` | `20` steps (`320` multi-turn episodes) | `802.3 s` | Reward **`+0.812 → +0.875`** (end `+0.938`), turns **`9.02 → 8.59`** |

See **[docs/COOKBOOK_RESULTS.md](docs/COOKBOOK_RESULTS.md)** for full step-by-step trajectories and sample generations.

---

## Quick Start

### Prerequisites
- **Hardware:** AMD RDNA3 GPU with 24 GiB VRAM (tested on RX 7900 XTX `gfx1100`), 32–64 GiB host RAM.
- **Software:** Linux with ROCm (`libamdhip64`, `libhiprtc`, `libhipblaslt`), Zig `0.17.1+`.
- **Weights:** Download `thinkingmachines/TML-d24-varloop-research` via Hugging Face (`hf download thinkingmachines/TML-d24-varloop-research`).

### 1. Build
```bash
zig build -Doptimize=ReleaseFast
zig build ar-bins -Doptimize=ReleaseFast
```

### 2. Start the Server
```bash
./zig-out/bin/inkling-tinker-server \
  --host 127.0.0.1 \
  --port 8080 \
  --model-dir ~/.cache/huggingface/hub/models--thinkingmachines--TML-d24-varloop-research/snapshots/<rev>
```

### 3. Use with Official Tinker SDK / `tinker-cookbook`
```python
import os, tinker
from tinker import types

os.environ["TINKER_API_KEY"] = "tml-local-dev-key"
svc = tinker.ServiceClient(base_url="http://127.0.0.1:8080")
tc = svc.create_lora_training_client(
    base_model="thinkingmachines/TML-d24-varloop-research", rank=20
)
# Works seamlessly with tinker_cookbook.supervised.train, preference.train_dpo, and rl.train!
```

### 4. Use with OpenAI or Anthropic Clients
```bash
# OpenAI Chat Completions (streaming + thinking + tools + json_schema / guided_regex)
curl -N http://127.0.0.1:8080/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "thinkingmachines/TML-d24-varloop-research",
    "messages": [{"role": "user", "content": "Solve: sum of bases b > 9 where 17_b divides 97_b."}],
    "reasoning_effort": "medium",
    "temperature": 0.0,
    "stream": true
  }'

# Anthropic Messages API (streaming + thinking + tool_use + output_config json_schema)
curl -N http://127.0.0.1:8080/v1/messages \
  -H "Content-Type: application/json" \
  -d '{
    "model": "thinkingmachines/TML-d24-varloop-research",
    "max_tokens": 256,
    "messages": [{"role": "user", "content": "Compute 17 * 23 as JSON."}],
    "output_config": {"format": {"type": "json_schema", "schema": {"type": "object", "properties": {"product": {"type": "integer"}}, "required": ["product"], "additionalProperties": false}}}
  }'
```

---

## Running Tests & Reproductions

```bash
# 1. Core numerical oracle + unit suites (11 FP64 guards + 6 Python math oracles + 5 Zig suites + 32K gate)
./.auto/checks.sh

# 2. Live OpenAI/Anthropic + Grammar + BFCL v4 + 3/3 AIME 2025 eval suite (12/12)
python3 tests/test_agentic_evals.py --model-dir <checkpoint-dir>

# 3. Real-weight benchmark (DSpark, HTTP TTFT/TPS, E2E RL, 12K P=3 training, 64K DecAttn)
AR_SYNTHETIC=0 ./.auto/measure.sh

# 4. Long-context 32K or full 128K NIAH + P=3 training verification
python3 tests/test_long_context.py --mode swarm32k   # up to 32K
python3 tests/test_long_context.py --mode full128k   # 64K + 128K

# 5. Full 5-recipe tinker-cookbook reproduction
/path/to/tinker-cookbook/.venv/bin/python tests/reproduce_cookbook_recipes.py --full
```

---

## Documentation
- **[Architecture & Kernel Guide](docs/ARCHITECTURE.md)** — VarLoop `P=3` execution, 128K double-buffered KV staging, OOM-safe tiled training, RDNA3 WMMA kernels, DSpark, and Tinker API v1 internals.
- **[Benchmarks & Verification](docs/BENCHMARKS.md)** — Full 18-round autoresearch leaderboard, roofline diagnostics, 1.5K–128K scaling, 12/12 agentic & AIME 2025 results, and 11 FP64 oracle guards.
- **[`tinker-cookbook` Results](docs/COOKBOOK_RESULTS.md)** — Detailed training curves and held-out evaluations across all 5 full cookbook recipes.
