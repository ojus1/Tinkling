# End-to-End `tinker-cookbook` Reproduction Results

All 5 recipes below ran **end-to-end against `inkling-tinker-server`** using the **unmodified official `tinker` Python SDK and `tinker-cookbook` training loops** (`supervised.train`, `preference.train_dpo`, `rl.train`) on real **`thinkingmachines/TML-d24-varloop-research`** (26.4B, VarLoop `P = 3`) weights on a single **24 GiB AMD RX 7900 XTX** (`< 21 GiB` VRAM, `< 10 GiB` host RAM).

Reproduce everything with one command:
```bash
/path/to/tinker-cookbook/.venv/bin/python tests/reproduce_cookbook_recipes.py --full
```

---

## Summary Table (5/5 Full Runs Verified Learning)

| # | Cookbook Recipe | Official Module | Scale | Wall Time | Primary Learning Metric | Result |
|---:|---|---|---|---:|---|---|
| 1 | **Chat SFT** | `tinker_cookbook.supervised.train` | `128` convs (`112` train / `16` test), `84` steps (`3` epochs) | `196.0 s` | Held-out `test/nll`: **`0.3654 → 0.2703`** (`-26.0%`, monotonic every eval!) | **PASS** |
| 2 | **Prompt Distillation** | `recipes/prompt_distillation` + `supervised.train` | `32` train / `16` unseen eval prompts, `64` steps (`8` epochs) | `148.7 s` | Train NLL `2.0806 → 0.0030`; **Unseen compliance (no sys prompt): `0/16 → 16/16` (`100%`)** | **PASS** |
| 3 | **Preference Learning (DPO)** | `tinker_cookbook.preference.train_dpo` | `20` pairs, `32` steps (`8` epochs), `beta = 0.1` | `238.6 s` | DPO loss **`0.6653 → 0.0099`** (`-98.5%`), margin **`+0.057 → +4.970`**, acc **`75% → 100%`** | **PASS** |
| 4 | **Online Math RL (GRPO)** | `recipes/math_rl/arithmetic_env.py` + `rl.train` | `30` steps (`480` on-policy rollouts, `G = 4`, `IS` loss) | `305.3 s` | Reward **`0.868 → 1.000`**; exact accuracy **`87.5% → 100.0%`** (`26` straight perfect steps!) | **PASS** |
| 5 | **Multi-Turn Agentic RL** | `recipes/multiplayer_rl/guess_number` + `rl.train` | `20` steps (`320` multi-turn episodes, `G = 4`, `IS` loss) | `802.3 s` | Multi-turn reward **`+0.812 → +0.875`** (finishing `+0.938`), turns **`9.02 → 8.59`** | **PASS** |

---

## Detailed Trajectories

### 1. Chat Supervised Fine-Tuning (`tinker_cookbook.supervised.train`)
- **Dataset:** Full `128`-conversation `tinker_cookbook/example_data/conversations.jsonl` (`112` train / `16` held-out test, `max_length = 512`, `batch_size = 4`, cosine LR `3e-2`, ELM `K = 20`).
- **Held-out `test/nll` curve (strictly monotonic decrease across all 6 evaluations):**
  - Step 1: `0.3654` → Step 15: `0.3245` → Step 29: `0.2980` → Step 43: `0.2839` → Step 57: `0.2766` → Step 71: **`0.2703`** (`-26.0%`).
- **Train batch NLL min:** `0.0476`.

### 2. Prompt Distillation (`recipes/prompt_distillation`)
- **Goal:** Internalize a strict persona system prompt (*"Start with `'Ahoy!'`, answer accurately in one pirate sentence, end with `'Arrr!'`"*) into an ELM soft prompt, save an immutable sampler checkpoint (`save_weights_for_sampler`), reload it via `create_sampling_client(model_path=...)`, and evaluate on **16 completely unseen QA prompts WITHOUT any system prompt**.
- **Train NLL:** `2.0806 → 0.0030` across `64` steps (`148.7 s`).
- **Unseen Held-Out Compliance (NO system prompt):**
  - **Before Distillation:** `0/16` (`0.0%`) — e.g. `Q: "What is the capital of Italy?"` → `"The capital of Italy is Rome."`
  - **After Distillation:** **`16/16` (`100.0%`)** — e.g. `Q: "What is the capital of Italy?"` → `"Ahoy! The capital of Italy is Rome. Arrr!"`

### 3. Direct Preference Optimization (`tinker_cookbook.preference.train_dpo`)
- **Mechanics exercised:** Reference logprobs via `compute_logprobs_async` (`/api/v1/forward`), custom signed-weight DPO gradients via `forward_backward_custom` (`/api/v1/forward_backward` with negative & positive weights), and AdamW updates (`beta = 0.1`, `32` steps, `238.6 s`).
- **Step-by-step progression:**

| Step | `dpo_loss` | `margin` | `accuracy` | `chosen_reward` | `rejected_reward` |
|---:|---:|---:|---:|---:|---:|
| 1 | `0.6653` | `+0.0568` | `75.0%` | `+0.0101` | `-0.0468` |
| 5 | `0.4612` | `+0.5885` | `100.0%` | `+0.1142` | `-0.4744` |
| 9 | `0.4196` | `+0.6847` | `100.0%` | `+0.1541` | `-0.5306` |
| 17 | `0.1918` | `+1.6208` | `100.0%` | `+0.7103` | `-0.9105` |
| 25 | `0.0481` | `+3.1929` | `100.0%` | `+1.1647` | `-2.0282` |
| **32** | **`0.0099`** | **`+4.9703`** | **`100.0%`** | **`+1.3326`** | **`-3.6378`** |

### 4. Online Math RL / GRPO (`recipes/math_rl/arithmetic_env.py` + `rl.train`)
- **Setup:** 3-digit × 2-digit mental multiplication (`batch_size = 4`, `group_size = 4` = `16` on-policy stochastic `T = 1.0` rollouts/step × `30` steps = **`480` live rollouts** in `305.3 s`), `importance_sampling` RL loss.
- **Reward trajectory:** `0.863, 0.812, 0.731, 0.931,` followed by **`1.000` for all 26 consecutive steps (Steps 5–30)**!
- **First-5 vs Last-5:** Reward `0.868 → 1.000`, Exact Accuracy **`87.5% → 100.0%`**.

### 5. Multi-Turn Agentic RL (`recipes/multiplayer_rl/guess_number` + `rl.train`)
- **Setup:** Multi-turn interactive binary-search number guessing (`batch_size = 4`, `train_group_size = 4` = `16` multi-turn episodes/step × `20` steps = **`320` multi-turn episodes** in `802.3 s`), `importance_sampling` RL loss, exercising immutable per-step sampler snapshots + multi-turn prefix KV caching across ~8–9 turns per episode.
- **First-4 vs Last-4:** Multi-turn reward **`+0.812 → +0.875`** (starting at `+0.625`, peaking at `+1.000`, finishing at `+0.938`), while average turns per episode improved from **`9.02 → 8.59`**.
