<div align="center">

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/tinkling-wordmark-light.png">
  <source media="(prefers-color-scheme: light)" srcset="assets/tinkling-wordmark-dark.png">
  <img src="assets/tinkling-wordmark-dark.png" alt="Tinkling" width="420">
</picture>

**Continual learning at home.**

A Tinker-compatible training and inference server for Thinking Machines' Inkling 2 Mini,<br>
on a single AMD RX 7900 XTX, up to 128K context, without giving up inference speed.

![Zig 0.17](https://img.shields.io/badge/Zig-0.17-f7a41d)
![ROCm](https://img.shields.io/badge/ROCm-gfx1100-ed1c24)
![VRAM](https://img.shields.io/badge/VRAM-under%2022%20GiB-2ea44f)
<!-- TODO: add a license badge once LICENSE exists -->

<!-- TODO: 20–30 s demo GIF here (assets/demo.gif): streaming chat, a training curve going down, nvtop showing VRAM. -->

</div>

- **Fully compatible with the Tinker SDK.** Point the official `tinker` client at `localhost`. [`tinker-cookbook`](https://github.com/thinking-machines-lab/tinker-cookbook) examples run out of the box: SFT, self-distillation, DPO, GRPO, and multi-turn RL.
- **Training doesn't slow down inference.** Instead of LoRA, Tinkling trains soft prompts: a few learned tokens prepended to the input. [Why that matters ↓](#soft-prompts-not-lora)
- **Native decode speed:** `81.5 tok/s`, or **`~113 tok/s`** with the official DSpark speculator, which works out of the box.
- **Up to 128K context** for both inference and training, in **under 22 GiB of VRAM**.
- **Also speaks OpenAI and Anthropic.** `/v1/chat/completions` and `/v1/messages` run on the same port, with 3-tier prefix KV caching for both base and soft-prompt adapters.
- **Bonus: ROFT on your own coding-agent traces.** Distill your Claude Code, Codex, or Antigravity sessions into the model, fully offline. It improved the model on Terminal-Bench 4.1.

---

## Numbers

One AMD RX 7900 XTX (24 GiB):

| What you're doing | Result |
|---|---|
| Chatting (single stream) | `81.5 tok/s`, or **`~113 tok/s`** with DSpark (lossless) |
| Streaming over the OpenAI / Anthropic API | `142–146 tok/s`, `56–60 ms` to first token |
| Reading long documents | `1,000–1,600 tok/s` prefill from 12K to 128K; exact needle retrieval at 128K |
| Training (12K-token sequence, forward + backward) | `~1,880 tok/s` (in-arena) / `~305 tok/s` (OOM-safe tiled long-seq) |
| One RL step (4 rollouts + forward + backward + optimizer) | `722 ms` |
| Peak VRAM, across every benchmark above | **`< 22 GiB`** |

Measured on `TML-d24-varloop-research` at 3 loop passes, which has the same architecture and size as Inkling 2 Mini. Full tables: [docs/BENCHMARKS.md](docs/BENCHMARKS.md).

---

## Quick start

You need: an AMD RX 7900 XTX (`gfx1100`), ROCm, Zig `0.17.1`, and about 64 GB of system RAM for long contexts.

```bash
# 1. Get the weights (~16 GiB on GPU once loaded)
hf download thinkingmachines/TML-d24-varloop-research

# 2. Build
zig build -Doptimize=ReleaseFast

# 3. Run: Tinker v1, OpenAI and Anthropic APIs, all on one port
./zig-out/bin/inkling-tinker-server --port 8080 \
  --model-dir ~/.cache/huggingface/hub/models--thinkingmachines--TML-d24-varloop-research/snapshots/<rev>
```

Train with the official Tinker SDK. The only change is `base_url`:

```python
import os, tinker

os.environ.setdefault("TINKER_API_KEY", "tml-local-dev-key")  # any key works locally
svc = tinker.ServiceClient(base_url="http://127.0.0.1:8080")
trainer = svc.create_lora_training_client(
    base_model="thinkingmachines/TML-d24-varloop-research",
    rank=32,  # rank = soft-prompt length
)
```

Chat with any OpenAI-compatible client:

```bash
curl http://127.0.0.1:8080/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "thinkingmachines/TML-d24-varloop-research",
    "messages": [{"role": "user", "content": "Explain looped transformers in two sentences."}],
    "stream": true
  }'
```

---

## Soft prompts, not LoRA

LoRA costs you decode speed. Left unmerged, it adds extra matmuls to every one of the model's 48 layer visits. Merging it means dequantizing and requantizing the NVFP4/MXFP8 expert weights.

So when you call `create_lora_training_client(rank=K)`, Tinkling trains a `K`-token soft prompt instead: `K` learned embeddings prepended in token space. You can train it with AdamW (ELM) or Muon (CSPD). The base weights never change, so:

- **Decode runs at native speed.** The soft prompt is prefilled into the KV cache once and reused across turns via the 3-tier prefix cache (keyed by soft-prompt hash).
- **The official DSpark speculator keeps working, even during RL.** It was trained against the frozen base model, so its guesses stay accurate.
- **It's tiny.** `180 KiB` at `K=20`, `2.3 MiB` at `K=256`. Sampler snapshots take about `6 ms`, so RL can refresh its sampler every step.
- **It's composable.** Separately trained prompts can be retrieved and combined (`/memories/compose`).

**The trade-off:** a soft prompt has far fewer trainable parameters than LoRA. That was enough for every recipe below, but it hasn't been tested on large fine-tuning jobs.

---

## `tinker-cookbook` recipes, out of the box

Unmodified cookbook training loops, small (smoke-test) scale, each under 15 minutes:

| Recipe | Scale | Result |
|---|---|---|
| **SFT (chat)** | 128 conversations, 84 steps | Held-out NLL `0.365 → 0.270` (`−26%`) |
| **Self-distillation (prompt distillation)** | 32 train / 16 unseen prompts | Follows the persona without its system prompt on `16/16` unseen prompts (from `0/16`) |
| **DPO** | 20 preference pairs, 32 steps | Preference accuracy `75% → 100%` |
| **GRPO (math)** | 480 rollouts | Accuracy `87.5% → 100%` |
| **Multi-turn RL (`guess_number`)** | 320 episodes | Reward `+0.81 → +0.88`, turns per game `9.0 → 8.6` |

Curves and sample outputs: [docs/COOKBOOK_RESULTS.md](docs/COOKBOOK_RESULTS.md). The runs register a small Inkling chat renderer; see [tests/reproduce_cookbook_recipes.py](tests/reproduce_cookbook_recipes.py).

---

## Bonus: ROFT, learn from your coding-agent traces

You probably already have hundreds of coding-agent sessions on disk. **ROFT (Retrospection-Only Fine-Tuning)** turns them into training data with no rollouts, no reward, and no verifier:

```mermaid
flowchart LR
    A["Your agent traces<br/>(Claude Code, Codex, Antigravity)"] --> B["Ask the model:<br/>what went right or wrong?"]
    B --> C["Short retrospection"]
    C --> D["Train a soft prompt to predict<br/>only the retrospection (masked loss)"]
```

The model never imitates the actions in the traces. It only learns to explain them, and that carries over to how it acts. ROFT is from [Light et al., 2026](https://arxiv.org/abs/2609.35741), who run it online, with the model generating fresh attempts as it trains. This is an offline variant that uses traces you already have.

Result on **Terminal-Bench 4.1** (**16 CPU tasks**: 8-task `dev_8` split + 8-task held-out `test_8` split, Terminus 2 harness, identical settings for every run). The base weights were frozen, and only a 128-token soft prompt (`~1.1 MiB`) was trained: **8 Muon steps on 64 retrospections, 36 minutes**.

| Metric (`eval_16`: `dev_8` + held-out `test_8`) | Base | Self-ROFT | Swarm-ROFT |
|---|---:|---:|---:|
| **Mean partial score** (share of each task's tests passed) | `0.326` | **`0.356` (`+3.0 pp`)** | **`0.351` (`+2.5 pp`)** |
| **Pooled unit tests passed** | `129/369` (`35.0%`) | **`243/467` (`52.0%`, `+17.1 pp`)** | **`236/467` (`50.5%`, `+15.6 pp`)** |
| **Tasks better / same / worse than base** | — | `3 / 12 / 1` *(0 regressions on `test_8`)* | **`4 / 11 / 1`** *(0 regressions on `test_8`)* |
| **Tasks fully solved** (240 s budget) | `0 / 16` | `0 / 16` | `0 / 16` |
| **Malformed-response warnings** | `58` | **`3` (`−94.8%`)** | **`3` (`−94.8%`)** |
| **Mean generated tokens** | `3,856` | `3,514` (`−8.9%`) | **`3,493` (`−9.4%`)** |

- **Self-ROFT** is fully at home: the model filters traces and writes its own retrospections on Tinkling (another 36 minutes).
- **Swarm-ROFT** uses retrospections authored by a swarm of Antigravity review agents (`Gemini 4 Neon`) that read each scrubbed trace and wrote paired diagnostic and efficiency retrospections; it also achieved a **`+4.77 pp`** turn-level credit-assignment gap (`+11.46 pp` on recovery turns) across 40 held-out sessions.
- **Held-out `test_8` with soft-prompt prefix caching live:** all three runs hit `37%–42%` prefix cache rates on equal turn budgets (`12.1–13.5` turns in 240 s), and both ROFT adapters improved mean partial score **`0.184 → 0.203` (`+1.9 pp`)** with **0 regressions** (`1W / 7T / 0L`). On `dev_8` (measured before soft-prompt prefix caching was enabled), both ROFT adapters still beat base (`0.468 → 0.508 / 0.499`) despite getting fewer turns in 240 s.

This is a small single-seed eval across 16 tasks (`dev_8` + `test_8`), and part of the pooled-test lift comes from avoiding destructive partial edits that broke gate/starter tests on `wal-recovery-ordering` and `react-lead-form` alongside direct code-edit wins on `bun-sourcemap-leak`, `session-window-debug`, and `mvcc-lsm-compaction`.

<details>
<summary>Per-task results (<code>dev_8</code> + held-out <code>test_8</code>)</summary>

| Split | Task | Base | Self-ROFT | Swarm-ROFT | What changed |
|---|---|---:|---:|---:|---|
| `dev_8` | `bun-sourcemap-leak` | `15/37` | **`24/37`** | `15/37` | Self-ROFT rewrote `release.ts`; base made no edits |
| `dev_8` | `wal-recovery-ordering` | `1/2` | **`82/97`** | **`82/97`** | Base's edit broke a gate test, stopping pytest early; both ROFT runs edited cleanly |
| `dev_8` | `session-window-debug` | `4/9` | `4/9` | **`5/9`** | Swarm-ROFT wrote a reproducer and fixed a bug; base used all 25 turns without an edit |
| `dev_8` | `mvcc-lsm-compaction` | `10/15` | `10/15` | **`11/15`** | Swarm-ROFT patched the C++ and added a regression test |
| `dev_8` | `cargo-flight-dispatch` | `18/40` | `18/40` | `18/40` | Tie |
| `dev_8` | `interleaved-vigenere` | `2/6` | `2/6` | `2/6` | Tie |
| `dev_8` | `risk-scorer-replay` | `2/5` | `2/5` | `2/5` | Tie |
| `dev_8` | `embedding-drift-monitor` | **`6/11`** | `3/11` | `3/11` | ROFT runs timed out while still profiling (measured prior to soft-prompt prefix caching) |
| `test_8` | `react-lead-form` | `56/164` | **`83/167`** | **`83/167`** | Base's partial `submitLead.ts` edit broke 27 starter tests; both ROFT runs avoided regressions |
| `test_8` | `photonic-waveguide-routing` | `12/14` | `12/14` | `12/14` | Tie |
| `test_8` | `shadow-relay` | `2/9` | `2/9` | `2/9` | Tie |
| `test_8` | `production-planning` | `1/20` | `1/20` | `1/20` | Tie |
| `test_8` | `batched-eval-parity` | `0/5` | `0/5` | `0/5` | Tie |
| `test_8` | `fin-saccr-rwa` | `0/24` | `0/24` | `0/24` | Tie |
| `test_8` | `ontology-kg-querying` | `0/1` | `0/1` | `0/1` | Tie |
| `test_8` | `sound-change-cascade` | `0/7` | `0/7` | `0/7` | Tie |

</details>

Scripts, data preparation, and eval harness: [experiments/roft/](experiments/roft/).

---

## What works

| Surface | Supported |
|---|---|
| **Tinker API v1** | Sessions, async futures, `forward`, `forward_backward`, `optim_step` (AdamW, Muon), sampling, save/load weights (with disk persistence via `--memory-dir`), sampler snapshots |
| **Tinker losses** | Cross-entropy (incl. signed weights for DPO), importance sampling, PPO, CISPO, DR-GRPO |
| **OpenAI API** | Streaming, `reasoning_effort`, tool calling, JSON-schema outputs, regex-constrained output |
| **Anthropic API** | Streaming, extended thinking, tool use, JSON-schema outputs, prompt caching |
| **Context** | Exact attention up to 128K tokens for inference and training |
| **Prefix cache** | Three tiers (VRAM → pinned RAM → NVMe) up to 16K multi-turn context, for both base model and trained soft prompts |

---

## Limits

- **Tested only on the RX 7900 XTX (`gfx1100`, 24 GB).** The kernels are written specifically for RDNA3 and this model's shapes.
- **Text only.** The model also accepts images, but Tinkling skips the vision tower.
- **Long contexts lean on the host.** Above 48K tokens the KV cache is staged in pinned system RAM. 128K training spills activations to NVMe and keeps 18 GiB of RAM free for the OS.
- **Long-sequence training (`T > 1536`) requires `pinned_prefix_swa=false`.** The 8 global-attention visits still attend directly to the full soft prompt across all 128K tokens.

---

## Docs

- [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md): system diagram, memory budget, KV staging, kernels
- [docs/BENCHMARKS.md](docs/BENCHMARKS.md): every measurement, plus agentic evals and AIME 2025 checks
- [docs/COOKBOOK_RESULTS.md](docs/COOKBOOK_RESULTS.md): full training trajectories
- [How it was optimized](.auto/leaderboard.md): the 18-round agent-driven benchmark loop behind the kernels

Verify it yourself:

```bash
zig build ar-bins -Doptimize=ReleaseFast
./.auto/checks.sh                                                # FP64 oracle + GPU test suites + 32K checks
python3 tests/test_agentic_evals.py --url http://127.0.0.1:8080  # OpenAI/Anthropic, tools, AIME 2025
python3 tests/reproduce_cookbook_recipes.py --full               # all 5 cookbook recipes (inside a tinker-cookbook venv)
```

---

## Acknowledgements

Thanks to [Thinking Machines Lab](https://thinkingmachines.ai) for Inkling 2 Mini, the Tinker API, and `tinker-cookbook`, and to the [ROFT authors](https://arxiv.org/abs/2609.35741).

<!-- TODO: ## License — add a LICENSE file. Without one, people legally can't use or fork the code. -->
