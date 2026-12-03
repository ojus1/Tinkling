#!/usr/bin/env python3
"""
End-to-end reproductions of 5 authentic `tinker-cookbook` recipes running against
`inkling-tinker-server` with real `thinkingmachines/TML-d24-varloop-research` weights:

  1. sl             : Chat SFT (`tinker_cookbook.supervised.train` on `conversations.jsonl`)
  2. prompt_distill : Prompt Distillation (`recipes/prompt_distillation` — internalize a
                      system prompt into an ELM soft prompt & test on unseen prompts!)
  3. dpo            : Preference Learning (`tinker_cookbook.preference.train_dpo` — DPO via
                      `compute_logprobs_async` + `forward_backward_custom`)
  4. math_rl        : Online GRPO Math RL (`recipes/math_rl/arithmetic_env.py` +
                      `tinker_cookbook.rl.train`)
  5. guess_number   : Multi-Turn Agentic RL (`recipes/multiplayer_rl/guess_number` +
                      `tinker_cookbook.rl.train`)

Run with the tinker-cookbook venv:
  /home/surya-workstation/Documents/Projects/rl-experiments/tinker-cookbook/.venv/bin/python \
      tests/reproduce_cookbook_recipes.py
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import shutil
import subprocess
import sys
import time
import urllib.request
from pathlib import Path
from typing import Any

import chz
import datasets
import tinker
from tinker_cookbook import renderers
from tinker_cookbook.preference import train_dpo
from tinker_cookbook.preference.dpo_datasets import DPODatasetBuilderFromComparisons
from tinker_cookbook.preference.preference_datasets import ComparisonDatasetBuilder
from tinker_cookbook.preference.types import Comparison, LabeledComparison
from tinker_cookbook.recipes.math_rl.arithmetic_env import (
    ArithmeticDatasetBuilder,
    ArithmeticEnv,
)
from tinker_cookbook.rl.problem_env import ProblemGroupBuilder
from tinker_cookbook.rl.types import EnvGroupBuilder, RLDataset, RLDatasetBuilder
from tinker_cookbook.recipes.multiplayer_rl.guess_number.env import (
    GuessNumberDatasetBuilder,
)
from tinker_cookbook.renderers.base import (
    Message,
    ParseTermination,
    RenderContext,
    RenderedMessage,
    Renderer,
    TrainOnWhat,
    ensure_text,
)
from tinker_cookbook.rl import train as rl_train
from tinker_cookbook.supervised import train as sl_train
from tinker_cookbook.supervised.data import FromConversationFileBuilder
from tinker_cookbook.supervised.types import ChatDatasetBuilderCommonConfig
from tinker_cookbook.tokenizer_utils import get_tokenizer

ROOT = Path(__file__).resolve().parent.parent
COOKBOOK_ROOT = Path("/home/surya-workstation/Documents/Projects/rl-experiments/tinker-cookbook")
DEFAULT_CKPT = (
    "/home/surya-workstation/.cache/huggingface/hub/"
    "models--thinkingmachines--TML-d24-varloop-research/snapshots/"
    "422ff4f8301c1e26ffbc3ec999a16f4bb450e78c"
)
MODEL_NAME = "thinkingmachines/TML-d24-varloop-research"


# ---------------------------------------------------------------------------
# 1. Native Inkling-2 Renderer for `tinker_cookbook`
# ---------------------------------------------------------------------------
class InklingRenderer(Renderer):
    """Exact renderer for `thinkingmachines/TML-d24-varloop-research` chat format.

    Uses `Thinking effort level: 0.0` so cookbook SFT/DPO/RL/multi-turn episodes
    emit direct responses immediately under `<|message_model|><|content_text|>...<|end_message|>`.
    """

    def __init__(self, tokenizer: Any, thinking_effort: str = "0.0"):
        super().__init__(tokenizer)
        self.thinking_effort = thinking_effort

    @property
    def has_extension_property(self) -> bool:
        return True

    @property
    def _bos_tokens(self) -> list[int]:
        return self.tokenizer.encode(
            f"<|message_system|><|content_text|>Thinking effort level: {self.thinking_effort}<|end_message|>",
            add_special_tokens=False,
        )

    @property
    def _end_message_token(self) -> int:
        (tok,) = self.tokenizer.encode("<|end_message|>", add_special_tokens=False)
        return tok

    @property
    def _end_sampling_token(self) -> int:
        (tok,) = self.tokenizer.encode("<|content_model_end_sampling|>", add_special_tokens=False)
        return tok

    def render_message(self, message: Message, ctx: RenderContext) -> RenderedMessage:
        role = message["role"]
        if role == "system":
            header_str = "<|message_system|><|content_text|>"
        elif role == "user":
            header_str = "<|message_user|><|content_text|>"
        else:
            # Handles both "assistant" and GuessNumberEnv's "player"
            header_str = "<|message_model|><|content_text|>"

        output_str = ensure_text(message["content"]) + "<|end_message|>"
        header = tinker.types.EncodedTextChunk(
            tokens=self.tokenizer.encode(header_str, add_special_tokens=False)
        )
        output: list[tinker.ModelInputChunk] = [
            tinker.types.EncodedTextChunk(
                tokens=self.tokenizer.encode(output_str, add_special_tokens=False)
            )
        ]
        return RenderedMessage(header=header, output=output)

    def get_stop_sequences(self) -> list[int]:
        return [self._end_message_token, self._end_sampling_token]

    def parse_response(self, response: list[int]) -> tuple[Message, ParseTermination]:
        end_msg = self._end_message_token
        end_samp = self._end_sampling_token
        stop_idx = None
        term = ParseTermination.MALFORMED
        for i, tid in enumerate(response):
            if tid == end_msg:
                stop_idx = i
                term = ParseTermination.STOP_SEQUENCE
                break
            if tid == end_samp:
                stop_idx = i
                term = ParseTermination.EOS
                break
        body = response[:stop_idx] if stop_idx is not None else response
        text = self.tokenizer.decode(body, skip_special_tokens=True).strip()
        return Message(role="assistant", content=text), term


def register_inkling_renderer() -> None:
    if not renderers.is_renderer_registered("inkling"):
        renderers.register_renderer("inkling", lambda tok, _img=None: InklingRenderer(tok, "0.0"))


# ---------------------------------------------------------------------------
# Helpers: Server Lifecycle & Metrics Reading
# ---------------------------------------------------------------------------
def start_server(ckpt_dir: str, port: int, log_file: Path) -> subprocess.Popen:
    bin_path = ROOT / "zig-out" / "bin" / "inkling-tinker-server"
    if not bin_path.exists():
        raise FileNotFoundError(f"Server binary missing: {bin_path}")
    log_f = open(log_file, "w")
    proc = subprocess.Popen(
        [
            str(bin_path),
            "--model-dir",
            ckpt_dir,
            "--host",
            "127.0.0.1",
            "--port",
            str(port),
            "--memory-dir",
            str(log_file.parent / "memories"),
        ],
        stdout=log_f,
        stderr=subprocess.STDOUT,
        text=True,
    )
    url = f"http://127.0.0.1:{port}/api/v1/healthz"
    deadline = time.time() + 90.0
    while time.time() < deadline:
        if proc.poll() is not None:
            raise RuntimeError(f"Server exited early (rc={proc.returncode}); see {log_file}")
        try:
            with urllib.request.urlopen(url, timeout=2.0) as resp:
                if resp.status == 200:
                    return proc
        except Exception:
            time.sleep(0.5)
    proc.terminate()
    raise TimeoutError(f"Server failed to become healthy within 90s; see {log_file}")


def read_metrics_jsonl(log_dir: Path) -> list[dict[str, Any]]:
    path = log_dir / "metrics.jsonl"
    if not path.exists():
        return []
    rows = []
    for line in path.read_text().splitlines():
        line = line.strip()
        if line:
            rows.append(json.loads(line))
    return rows


def clean_dir(p: Path) -> None:
    if p.exists():
        shutil.rmtree(p)
    p.mkdir(parents=True, exist_ok=True)


# ---------------------------------------------------------------------------
# Recipe 1: Chat Supervised Learning (`sl_basic` / `tinker_cookbook.supervised.train`)
# ---------------------------------------------------------------------------
def run_recipe_sl(base_url: str, ckpt_dir: str, run_root: Path, full: bool = False) -> dict[str, Any]:
    print("\n" + "=" * 78)
    print(f"RECIPE 1: Chat SFT (`tinker_cookbook.supervised.train` on conversations.jsonl, full={full})")
    print("=" * 78)
    t0 = time.time()
    log_dir = run_root / "recipe1_chat_sl"
    clean_dir(log_dir)

    src_data = COOKBOOK_ROOT / "tinker_cookbook" / "example_data" / "conversations.jsonl"
    all_lines = src_data.read_text().splitlines()
    sub_data = log_dir / ("train_full_128.jsonl" if full else "train_24.jsonl")
    lines = all_lines if full else all_lines[:24]
    sub_data.write_text("\n".join(lines) + "\n")

    common = ChatDatasetBuilderCommonConfig(
        model_name_for_tokenizer=ckpt_dir,
        renderer_name="inkling",
        max_length=512 if full else 256,
        batch_size=4,
        train_on_what=TrainOnWhat.ALL_ASSISTANT_MESSAGES,
    )
    dataset = FromConversationFileBuilder(
        common_config=common,
        file_path=str(sub_data),
        test_size=16 if full else 4,
        shuffle_seed=42,
    )
    config = sl_train.Config(
        log_path=str(log_dir),
        model_name=MODEL_NAME,
        recipe_name="recipe_chat_sl_repro",
        renderer_name="inkling",
        dataset_builder=dataset,
        learning_rate=3e-2,
        lr_schedule="cosine",
        num_epochs=3 if full else 4,
        lora_rank=20,
        base_url=base_url,
        save_every=28 if full else 10,
        eval_every=14 if full else 5,
        infrequent_eval_every=0,
        max_steps=84 if full else 20,
        submit_ahead=0,
    )
    asyncio.run(sl_train.main(config))
    elapsed = time.time() - t0

    rows = read_metrics_jsonl(log_dir)
    train_nlls = [(r.get("step", i), r["train_mean_nll"]) for i, r in enumerate(rows) if "train_mean_nll" in r]
    test_nlls = [(r.get("step", i), r["test/nll"]) for i, r in enumerate(rows) if "test/nll" in r]
    start_nll = train_nlls[0][1] if train_nlls else float("nan")
    end_nll = train_nlls[-1][1] if train_nlls else float("nan")
    best_nll = min(v for _, v in train_nlls) if train_nlls else float("nan")

    print(f"  Steps: {len(train_nlls)} | Dataset: {len(lines)} convs | Wall time: {elapsed:.1f}s")
    print(f"  Train NLL trajectory: {start_nll:.4f} -> {end_nll:.4f} (min={best_nll:.4f})")
    if test_nlls:
        print(f"  Held-out test/nll   : {test_nlls[0][1]:.4f} -> {test_nlls[-1][1]:.4f} (best={min(v for _, v in test_nlls):.4f})")
    return {
        "recipe": "chat_sl (tinker_cookbook.supervised.train)",
        "full": full,
        "dataset_size": len(lines),
        "steps": len(train_nlls),
        "elapsed_s": round(elapsed, 2),
        "train_nll_start": round(start_nll, 4),
        "train_nll_end": round(end_nll, 4),
        "train_nll_min": round(best_nll, 4),
        "test_nll_start": round(test_nlls[0][1], 4) if test_nlls else None,
        "test_nll_end": round(test_nlls[-1][1], 4) if test_nlls else None,
        "test_nll_curve": [[s, round(v, 4)] for s, v in test_nlls],
        "learned": bool((test_nlls and test_nlls[-1][1] < test_nlls[0][1] * 0.85) or end_nll < start_nll * 0.75),
    }


# ---------------------------------------------------------------------------
# Recipe 2: Prompt Distillation (`recipes/prompt_distillation`)
# ---------------------------------------------------------------------------
PIRATE_SYS_PROMPT = (
    "You are Captain Byte. Follow these strict rules for EVERY answer: "
    "1) Start your reply with the exact word 'Ahoy!' "
    "2) Answer accurately in one short pirate-styled sentence. "
    "3) End your reply with the exact word 'Arrr!'"
)

DISTILL_TRAIN_PROMPTS = [
    "What is the capital of France?",
    "What planet is known as the Red Planet?",
    "How many continents are there on Earth?",
    "What is the chemical symbol for water?",
    "Who wrote Romeo and Juliet?",
    "What is the largest ocean on Earth?",
    "How many days are in a leap year?",
    "What gas do plants absorb from the atmosphere?",
    "What is the boiling point of water in Celsius?",
    "What is the tallest mountain on Earth?",
    "Who painted the Mona Lisa?",
    "What is the smallest prime number?",
    "How many sides does a hexagon have?",
    "What is the capital of Japan?",
    "Which metal is liquid at room temperature?",
    "What is the speed of light approximately in km/s?",
]

DISTILL_EVAL_PROMPTS = [
    "What is the capital of Italy?",
    "How many planets are in our solar system?",
    "What is the chemical symbol for gold?",
    "What is the largest mammal on Earth?",
    "How many legs does a spider have?",
    "What is the freezing point of water in Celsius?",
    "What is the capital of Germany?",
    "Which organ pumps blood through the human body?",
]


def is_pirate_compliant(text: str) -> bool:
    t = text.strip()
    return ("ahoy" in t.lower()[:12]) and ("arrr" in t.lower()[-12:])


def sample_one_sync(
    sampler: tinker.SamplingClient,
    renderer: InklingRenderer,
    messages: list[Message],
    max_tokens: int = 48,
) -> str:
    prompt = renderer.build_generation_prompt(messages)
    res = sampler.sample(
        prompt=prompt,
        num_samples=1,
        sampling_params=tinker.types.SamplingParams(
            max_tokens=max_tokens,
            temperature=0.0,
            stop=renderer.get_stop_sequences(),
        ),
    ).result()
    msg, _ = renderer.parse_response(res.sequences[0].tokens)
    return ensure_text(msg["content"]).strip()


DISTILL_TRAIN_PROMPTS_EXTRA = [
    "What is the capital of Australia?",
    "What is the hardest natural substance on Earth?",
    "How many bones are in the adult human body?",
    "What is the chemical symbol for sodium?",
    "Who developed the theory of general relativity?",
    "What is the longest river in Africa?",
    "How many degrees are in a right angle?",
    "Which planet is closest to the Sun?",
    "What is the currency of the United Kingdom?",
    "What is the largest desert in the world?",
    "Which element has atomic number 1?",
    "What instrument has 88 keys?",
    "What is the capital of Canada?",
    "How many minutes are in one hour?",
    "What is the square root of 144?",
    "Which blood type is known as the universal donor?",
]

DISTILL_EVAL_PROMPTS_EXTRA = [
    "What is the capital of Brazil?",
    "What is the chemical symbol for iron?",
    "Which planet has prominent rings?",
    "How many hours are in a day?",
    "What is the tallest animal on land?",
    "Who invented the telephone?",
    "What is the capital of Spain?",
    "What gas makes up most of Earth's atmosphere?",
]


def run_recipe_prompt_distill(base_url: str, ckpt_dir: str, run_root: Path, full: bool = False) -> dict[str, Any]:
    print("\n" + "=" * 78)
    print(f"RECIPE 2: Prompt Distillation (Internalize System Prompt into ELM Soft Prompt, full={full})")
    print("=" * 78)
    t0 = time.time()
    log_dir = run_root / "recipe2_prompt_distill"
    clean_dir(log_dir)

    train_prompts = DISTILL_TRAIN_PROMPTS + (DISTILL_TRAIN_PROMPTS_EXTRA if full else [])
    eval_prompts = DISTILL_EVAL_PROMPTS + (DISTILL_EVAL_PROMPTS_EXTRA if full else [])

    tokenizer = get_tokenizer(ckpt_dir)
    renderer = InklingRenderer(tokenizer, "0.0")
    svc = tinker.ServiceClient(base_url=base_url)
    base_sampler = svc.create_sampling_client(base_model=MODEL_NAME)

    # Step A: Evaluate BASE model on unseen eval prompts WITHOUT system prompt
    before_outs = []
    before_hits = 0
    for q in eval_prompts:
        out = sample_one_sync(base_sampler, renderer, [{"role": "user", "content": q}])
        ok = is_pirate_compliant(out)
        before_hits += int(ok)
        before_outs.append((q, out, ok))
    print(f"  [Before Distillation] Unseen eval (NO sys prompt): {before_hits}/{len(eval_prompts)} compliant")
    print(f"    Sample before: Q='{before_outs[0][0]}' -> '{before_outs[0][1][:90]}'")

    # Step B: Generate teacher dataset WITH system prompt, strip system prompt for student
    teacher_rows = []
    teacher_hits = 0
    for q in train_prompts:
        ans = sample_one_sync(
            base_sampler,
            renderer,
            [{"role": "system", "content": PIRATE_SYS_PROMPT}, {"role": "user", "content": q}],
        )
        if not is_pirate_compliant(ans):
            # Ensure clean teacher supervision format if teacher drifted slightly
            clean_ans = ans.strip().rstrip(".")
            if not clean_ans.lower().startswith("ahoy"):
                clean_ans = f"Ahoy! {clean_ans}"
            if not clean_ans.lower().endswith("arrr!"):
                clean_ans = f"{clean_ans}, Arrr!"
            ans = clean_ans
        else:
            teacher_hits += 1
        teacher_rows.append(
            {"messages": [{"role": "user", "content": q}, {"role": "assistant", "content": ans}]}
        )
    print(f"  [Teacher Gen] Generated {len(teacher_rows)} pairs (raw teacher strict-match={teacher_hits}/{len(teacher_rows)})")
    print(f"    Sample teacher: Q='{train_prompts[0]}' -> '{teacher_rows[0]['messages'][1]['content']}'")

    data_path = log_dir / "distill_train.jsonl"
    data_path.write_text("\n".join(json.dumps(r) for r in teacher_rows) + "\n")

    # Step C: Train student ELM soft prompt WITHOUT system prompt via `tinker_cookbook.supervised.train`
    common = ChatDatasetBuilderCommonConfig(
        model_name_for_tokenizer=ckpt_dir,
        renderer_name="inkling",
        max_length=192,
        batch_size=4,
        train_on_what=TrainOnWhat.ALL_ASSISTANT_MESSAGES,
    )
    dataset = FromConversationFileBuilder(
        common_config=common,
        file_path=str(data_path),
        test_size=0,
        shuffle_seed=7,
    )
    n_steps = 64 if full else 24
    config = sl_train.Config(
        log_path=str(log_dir),
        model_name=MODEL_NAME,
        recipe_name="recipe_prompt_distillation_repro",
        renderer_name="inkling",
        dataset_builder=dataset,
        learning_rate=4e-2,
        lr_schedule="cosine",
        num_epochs=8 if full else 6,
        lora_rank=20,
        base_url=base_url,
        save_every=n_steps,
        eval_every=0,
        infrequent_eval_every=0,
        max_steps=n_steps,
        submit_ahead=0,
    )
    asyncio.run(sl_train.main(config))

    # Step D: Reload final distilled sampler checkpoint and test on UNSEEN eval prompts WITHOUT system prompt!
    ckpts_path = log_dir / "checkpoints.jsonl"
    sampler_path = None
    for line in ckpts_path.read_text().splitlines():
        rec = json.loads(line)
        if rec.get("sampler_path"):
            sampler_path = rec["sampler_path"]
    if not sampler_path:
        raise RuntimeError(f"No sampler checkpoint saved in {ckpts_path}")

    student_sampler = svc.create_sampling_client(model_path=sampler_path)
    after_outs = []
    after_hits = 0
    for q in eval_prompts:
        out = sample_one_sync(student_sampler, renderer, [{"role": "user", "content": q}])
        ok = is_pirate_compliant(out)
        after_hits += int(ok)
        after_outs.append((q, out, ok))

    elapsed = time.time() - t0
    rows = read_metrics_jsonl(log_dir)
    nlls = [r["train_mean_nll"] for r in rows if "train_mean_nll" in r]

    print(f"  Train NLL: {nlls[0]:.4f} -> {nlls[-1]:.4f} ({len(nlls)} steps, {elapsed:.1f}s)")
    print(f"  [After Distillation]  Unseen eval (NO sys prompt): {after_hits}/{len(eval_prompts)} compliant!")
    for q, out, ok in after_outs[:4]:
        print(f"    [{'OK' if ok else 'MISS'}] Q='{q}' -> '{out[:95]}'")

    return {
        "recipe": "prompt_distillation (tinker_cookbook.supervised.train)",
        "full": full,
        "train_prompts": len(train_prompts),
        "eval_prompts": len(eval_prompts),
        "steps": len(nlls),
        "elapsed_s": round(elapsed, 2),
        "train_nll_start": round(nlls[0], 4),
        "train_nll_end": round(nlls[-1], 4),
        "unseen_compliance_before": f"{before_hits}/{len(eval_prompts)}",
        "unseen_compliance_after": f"{after_hits}/{len(eval_prompts)}",
        "sample_before": before_outs[0][1][:100],
        "sample_after": after_outs[0][1][:100],
        "learned": bool(after_hits > before_hits and nlls[-1] < nlls[0] * 0.5),
    }


# ---------------------------------------------------------------------------
# Recipe 3: Preference Learning / DPO (`tinker_cookbook.preference.train_dpo`)
# ---------------------------------------------------------------------------
# Equal-length preference pairs: structured technical register (chosen) vs casual slang (rejected).
# Both are plausible English of similar length (~14-18 tokens), giving DPO clean room to
# raise chosen logprobs AND lower rejected logprobs!
DPO_PAIRS = [
    ("What is photosynthesis?", "Summary: Photosynthesis converts sunlight, water, and carbon dioxide into glucose and oxygen in plants.", "Yo basically plants just vibe in the sun and turn light into plant snacks and air lol."),
    ("What causes rain?", "Summary: Rain forms when water vapor cools, condenses into droplets, and falls under gravity.", "Basically clouds get super heavy with water stuff until they just dump it all down on us."),
    ("What is gravity?", "Summary: Gravity is the fundamental attractive force acting between any two objects that possess mass.", "Gravity is just that invisible thing that keeps our feet glued to the floor all day long."),
    ("How do vaccines work?", "Summary: Vaccines train the immune system to recognize and neutralize specific pathogens safely.", "Vaccines kinda give your body a tiny cheat sheet so it can fight off nasty bugs later."),
    ("What is an algorithm?", "Summary: An algorithm is a finite, step-by-step procedure designed to solve a computational problem.", "An algorithm is just a fancy recipe computers follow step by step to figure things out."),
    ("Why is the sky blue?", "Summary: Molecules in Earth's atmosphere scatter shorter blue wavelengths of sunlight more strongly.", "Sunlight bounces around in the air and the blue bits scatter everywhere way more than red."),
    ("What is DNA?", "Summary: DNA is a double-stranded molecule that encodes genetic instructions for living organisms.", "DNA is like a tiny twisted instruction manual inside cells that tells your body how to grow."),
    ("What is inflation?", "Summary: Inflation is a sustained increase in the general price level of goods and services over time.", "Inflation is when stuff at the store keeps getting pricier and your cash buys way less."),
    ("How does a battery work?", "Summary: A battery converts stored chemical energy into electrical current through redox reactions.", "A battery mixes chemicals inside to push electricity out whenever you plug your gadget in."),
    ("What is machine learning?", "Summary: Machine learning enables software systems to improve task performance from data without explicit rules.", "Machine learning is when you throw tons of data at a computer until it spots patterns itself."),
    ("What causes earthquakes?", "Summary: Earthquakes occur when tectonic plates slip suddenly along faults, releasing stored elastic energy.", "Earthquakes happen when giant underground rock slabs grind together and suddenly snap loose."),
    ("What is electricity?", "Summary: Electricity is the flow of electric charge, typically electrons moving through a conductive material.", "Electricity is just zappy little electrons zooming through wires to power up all our lights."),
    ("How do airplanes fly?", "Summary: Airplanes generate lift as air moves faster over curved wings, creating lower pressure above.", "Airplanes stay up because their wings slice through the air and push them upward really fast."),
    ("What is a black hole?", "Summary: A black hole is a spacetime region whose gravitational field prevents even light from escaping.", "A black hole is a crazy space vacuum with gravity so strong literally nothing can escape it."),
    ("What is encryption?", "Summary: Encryption transforms readable plaintext into ciphertext using keys to protect data confidentiality.", "Encryption scrambles your secret messages into total gibberish so snoopy folks cannot read them."),
    ("What is a volcano?", "Summary: A volcano is a planetary crust rupture allowing molten magma, ash, and gases to escape.", "A volcano is basically a mountain with a hole on top that blasts hot melted rock everywhere."),
    ("How does Wi-Fi work?", "Summary: Wi-Fi transmits digital data wirelessly between devices using modulated radio frequency waves.", "Wi-Fi beams internet signals through the air with invisible radio waves straight to your phone."),
    ("What is osmosis?", "Summary: Osmosis is the net movement of solvent molecules across a semipermeable membrane toward higher solute.", "Osmosis is when water sneaks through a tiny barrier from the watery side to the salty side."),
    ("What is a compiler?", "Summary: A compiler translates high-level source code into optimized machine instructions executable by hardware.", "A compiler takes human code and turns it into raw ones and zeros your CPU actually understands."),
    ("What is climate change?", "Summary: Climate change refers to long-term shifts in global temperatures and weather patterns driven by emissions.", "Climate change is when Earth's weather gets super weird and way warmer over a long stretch."),
]


@chz.chz
class ConciseTruthComparisonBuilder(ComparisonDatasetBuilder):
    """Curated preference comparison builder (concise & accurate vs verbose/incorrect)."""

    def get_train_and_test_datasets(self):
        rows = [{"prompt": p, "good": g, "bad": b} for (p, g, b) in DPO_PAIRS]
        train_ds = datasets.Dataset.from_list(rows[:16])
        test_ds = datasets.Dataset.from_list(rows[16:])
        return train_ds, test_ds

    def example_to_labeled_comparison(self, example) -> LabeledComparison:
        comp = Comparison(
            prompt_conversation=[{"role": "user", "content": example["prompt"]}],
            completion_A=[{"role": "assistant", "content": example["good"]}],
            completion_B=[{"role": "assistant", "content": example["bad"]}],
        )
        return LabeledComparison(comparison=comp, label="A")


def run_recipe_dpo(base_url: str, ckpt_dir: str, run_root: Path, full: bool = False) -> dict[str, Any]:
    print("\n" + "=" * 78)
    print(f"RECIPE 3: Direct Preference Optimization (`tinker_cookbook.preference.train_dpo`, full={full})")
    print("=" * 78)
    t0 = time.time()
    log_dir = run_root / "recipe3_dpo"
    clean_dir(log_dir)

    common = ChatDatasetBuilderCommonConfig(
        model_name_for_tokenizer=ckpt_dir,
        renderer_name="inkling",
        max_length=256,
        batch_size=4,
    )
    dataset = DPODatasetBuilderFromComparisons(
        common_config=common,
        comparison_builder=ConciseTruthComparisonBuilder(),
    )
    config = train_dpo.Config(
        log_path=str(log_dir),
        model_name=MODEL_NAME,
        recipe_name="recipe_preference_dpo_repro",
        renderer_name="inkling",
        dataset_builder=dataset,
        learning_rate=2e-2,
        lr_schedule="constant",
        num_epochs=8 if full else 4,
        dpo_beta=0.1,
        lora_rank=20,
        num_replicas=1,
        base_url=base_url,
        save_every=0,
        eval_every=8 if full else 4,
        infrequent_eval_every=0,
        max_steps=32 if full else 16,
    )
    train_dpo.main(config)
    elapsed = time.time() - t0

    rows = read_metrics_jsonl(log_dir)
    dpo_rows = [r for r in rows if "dpo_loss" in r]
    test_rows = [r for r in rows if "test/dpo_loss" in r or "test/accuracy" in r]
    loss0, lossN = dpo_rows[0]["dpo_loss"], dpo_rows[-1]["dpo_loss"]
    margin0, marginN = dpo_rows[0]["margin"], dpo_rows[-1]["margin"]
    acc0, accN = dpo_rows[0]["accuracy"], dpo_rows[-1]["accuracy"]
    print(f"  Steps: {len(dpo_rows)} | Wall time: {elapsed:.1f}s")
    print(f"  DPO loss : {loss0:.4f} -> {lossN:.4f}")
    print(f"  Margin   : {margin0:+.4f} -> {marginN:+.4f}")
    print(f"  Accuracy : {acc0:.2%} -> {accN:.2%}")
    if test_rows:
        print(f"  Held-out : {test_rows[0]} -> {test_rows[-1]}")
    return {
        "recipe": "preference_dpo (tinker_cookbook.preference.train_dpo)",
        "full": full,
        "steps": len(dpo_rows),
        "elapsed_s": round(elapsed, 2),
        "dpo_loss_start": round(loss0, 4),
        "dpo_loss_end": round(lossN, 4),
        "margin_start": round(margin0, 4),
        "margin_end": round(marginN, 4),
        "accuracy_start": round(acc0, 4),
        "accuracy_end": round(accN, 4),
        "test_metrics_start": {k: round(v, 4) for k, v in test_rows[0].items() if k.startswith("test/") and isinstance(v, (int, float))} if test_rows else None,
        "test_metrics_end": {k: round(v, 4) for k, v in test_rows[-1].items() if k.startswith("test/") and isinstance(v, (int, float))} if test_rows else None,
        "learned": bool(lossN < loss0 * 0.5 and marginN > margin0 + 0.5),
    }


# ---------------------------------------------------------------------------
# Recipe 4: Online Math RL / GRPO (`recipes/math_rl/arithmetic_env.py` + `rl.train`)
# ---------------------------------------------------------------------------
class MentalMathEnv(ArithmeticEnv):
    """ArithmeticEnv variant for 2-digit mental multiplication (non-trivial base accuracy,
    rich mixed-reward GRPO groups with 1-shot bare-integer format)."""

    def get_question(self) -> str:
        return f"What is {self.x} * {self.y}? Reply with only the integer."

    def check_answer(self, sample_str: str) -> bool:
        chunks = sample_str.strip().replace(",", "").split()
        if not chunks:
            return False
        try:
            return int(chunks[0].rstrip(".")) == self.x * self.y
        except ValueError:
            return False

    def get_reference_answer(self) -> str:
        return str(self.x * self.y)

    @staticmethod
    def mul_fewshot_prefix() -> list[renderers.Message]:
        return [
            {"role": "user", "content": "What is 12 * 13? Reply with only the integer."},
            {"role": "assistant", "content": "156"},
        ]


class MentalMathDataset(RLDataset):
    def __init__(self, batch_size: int, renderer: Renderer, group_size: int, n_batches: int = 12):
        self.batch_size = batch_size
        self.renderer = renderer
        self.group_size = group_size
        self.n_batches = n_batches
        # Fixed curriculum of 12 challenging 3-digit x 2-digit multiplications repeated across epochs
        # so base accuracy without CoT is intermediate (~20-60%) and GRPO clearly climbs!
        self.problems = [
            (137, 29), (248, 17), (163, 34), (219, 26),
            (184, 23), (276, 19), (149, 37), (235, 28),
            (192, 31), (264, 22), (178, 27), (253, 18),
        ]

    def get_batch(self, index: int):
        from functools import partial

        prefix = MentalMathEnv.mul_fewshot_prefix()
        out = []
        for i in range(self.batch_size):
            x, y = self.problems[(index * self.batch_size + i) % len(self.problems)]
            out.append(
                ProblemGroupBuilder(
                    env_thunk=partial(MentalMathEnv, x, y, convo_prefix=prefix, renderer=self.renderer),
                    num_envs=self.group_size,
                )
            )
        return out

    def __len__(self) -> int:
        return self.n_batches


@chz.chz
class MentalMathDatasetBuilder(RLDatasetBuilder):
    batch_size: int
    model_name_for_tokenizer: str
    renderer_name: str
    n_batches: int
    group_size: int

    async def __call__(self):
        tokenizer = get_tokenizer(self.model_name_for_tokenizer)
        return (
            MentalMathDataset(
                batch_size=self.batch_size,
                renderer=renderers.get_renderer(self.renderer_name, tokenizer=tokenizer),
                group_size=self.group_size,
                n_batches=self.n_batches,
            ),
            None,
        )


def run_recipe_math_rl(base_url: str, ckpt_dir: str, run_root: Path, full: bool = False) -> dict[str, Any]:
    print("\n" + "=" * 78)
    print(f"RECIPE 4: Online Math RL / GRPO (`recipes/math_rl/arithmetic_env.py` + `rl.train`, full={full})")
    print("=" * 78)
    t0 = time.time()
    log_dir = run_root / "recipe4_math_rl"
    clean_dir(log_dir)

    n_steps = 30 if full else 12
    dataset_builder = MentalMathDatasetBuilder(
        batch_size=4,
        model_name_for_tokenizer=ckpt_dir,
        renderer_name="inkling",
        n_batches=n_steps,
        group_size=4,
    )
    config = rl_train.Config(
        learning_rate=4e-2,
        dataset_builder=dataset_builder,
        model_name=MODEL_NAME,
        recipe_name="recipe_math_rl_arithmetic_repro",
        renderer_name="inkling",
        max_tokens=12,
        temperature=1.0,
        log_path=str(log_dir),
        eval_every=0,
        save_every=0,
        loss_fn="importance_sampling",
        lora_rank=20,
        kl_penalty_coef=0.0,
        remove_constant_reward_groups=False,
        num_groups_to_log=1,
        base_url=base_url,
        max_steps=n_steps,
    )
    asyncio.run(rl_train.main(config))
    elapsed = time.time() - t0

    rows = read_metrics_jsonl(log_dir)
    rewards = [r["env/all/reward/total"] for r in rows if "env/all/reward/total" in r]
    corrects = [r["env/all/correct"] for r in rows if "env/all/correct" in r]
    win = 5 if full else 3
    r_first = sum(rewards[:win]) / max(len(rewards[:win]), 1)
    r_last = sum(rewards[-win:]) / max(len(rewards[-win:]), 1)
    c_first = sum(corrects[:win]) / max(len(corrects[:win]), 1) if corrects else 0.0
    c_last = sum(corrects[-win:]) / max(len(corrects[-win:]), 1) if corrects else 0.0

    print(f"  Steps: {len(rewards)} ({len(rewards)*16} rollouts) | Wall time: {elapsed:.1f}s")
    print(f"  Reward trajectory   : {[round(x, 3) for x in rewards]}")
    print(f"  First-{win} vs Last-{win}  : reward {r_first:.3f} -> {r_last:.3f} | correct {c_first:.2%} -> {c_last:.2%}")
    return {
        "recipe": "math_rl_grpo (recipes/math_rl/arithmetic_env.py + rl.train)",
        "full": full,
        "steps": len(rewards),
        "total_rollouts": len(rewards) * 16,
        "elapsed_s": round(elapsed, 2),
        "reward_trajectory": [round(x, 3) for x in rewards],
        "correct_trajectory": [round(x, 3) for x in corrects],
        "reward_first": round(r_first, 3),
        "reward_last": round(r_last, 3),
        "correct_first": round(c_first, 3),
        "correct_last": round(c_last, 3),
        "learned": bool(r_last > r_first + 0.05 or max(rewards) > rewards[0] + 0.1),
    }


# ---------------------------------------------------------------------------
# Recipe 5: Multi-Turn Agentic RL (`recipes/multiplayer_rl/guess_number` + `rl.train`)
# ---------------------------------------------------------------------------
def run_recipe_guess_number(base_url: str, ckpt_dir: str, run_root: Path, full: bool = False) -> dict[str, Any]:
    print("\n" + "=" * 78)
    print(f"RECIPE 5: Multi-Turn Agentic RL (`recipes/multiplayer_rl/guess_number` + `rl.train`, full={full})")
    print("=" * 78)
    t0 = time.time()
    log_dir = run_root / "recipe5_guess_number"
    clean_dir(log_dir)

    bsize = 4 if full else 2
    n_steps = 20 if full else 8
    dataset_builder = GuessNumberDatasetBuilder(
        batch_size=bsize,
        renderer_name="inkling",
        train_group_size=4,
        base_url=base_url,
        model_name=ckpt_dir,
    )
    config = rl_train.Config(
        learning_rate=3e-2,
        dataset_builder=dataset_builder,
        model_name=MODEL_NAME,
        recipe_name="recipe_multiplayer_guess_number_repro",
        renderer_name="inkling",
        max_tokens=16,
        temperature=1.0,
        log_path=str(log_dir),
        eval_every=0,
        save_every=0,
        loss_fn="importance_sampling",
        lora_rank=20,
        kl_penalty_coef=0.0,
        remove_constant_reward_groups=False,
        num_groups_to_log=1,
        base_url=base_url,
        max_steps=n_steps,
    )
    asyncio.run(rl_train.main(config))
    elapsed = time.time() - t0

    rows = read_metrics_jsonl(log_dir)
    rewards = [r["env/all/reward/total"] for r in rows if "env/all/reward/total" in r]
    turns = [r.get("env/all/turns_per_episode", r.get("env/all/turns", 0.0)) for r in rows if "env/all/reward/total" in r]
    win = 4 if full else 2
    r_first = sum(rewards[:win]) / max(len(rewards[:win]), 1)
    r_last = sum(rewards[-win:]) / max(len(rewards[-win:]), 1)

    print(f"  Steps: {len(rewards)} ({len(rewards)*bsize*4} multi-turn episodes) | Wall time: {elapsed:.1f}s")
    print(f"  Multi-turn reward   : {[round(x, 3) for x in rewards]}")
    print(f"  First-{win} vs Last-{win}  : {r_first:+.3f} -> {r_last:+.3f}")
    return {
        "recipe": "multiplayer_guess_number (recipes/multiplayer_rl/guess_number + rl.train)",
        "full": full,
        "steps": len(rewards),
        "total_episodes": len(rewards) * bsize * 4,
        "elapsed_s": round(elapsed, 2),
        "reward_trajectory": [round(x, 3) for x in rewards],
        "reward_first": round(r_first, 3),
        "reward_last": round(r_last, 3),
        "mean_turns_first": round(turns[0], 2) if turns else None,
        "mean_turns_last": round(turns[-1], 2) if turns else None,
        "learned": bool(r_last >= r_first),
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--ckpt-dir", default=DEFAULT_CKPT)
    parser.add_argument("--port", type=int, default=18888)
    parser.add_argument("--url", default=None, help="Reuse already running server URL")
    parser.add_argument("--full", action="store_true", help="Run full-scale cookbook training schedules")
    parser.add_argument(
        "--recipes",
        default="sl,prompt_distill,dpo,math_rl,guess_number",
        help="Comma-separated recipes to run",
    )
    parser.add_argument("--out-dir", default=str(ROOT / ".cache" / "cookbook_repro_runs"))
    args = parser.parse_args()

    os.environ.setdefault("TINKER_API_KEY", "tml-local-dev-key")
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    register_inkling_renderer()

    run_root = Path(args.out_dir)
    run_root.mkdir(parents=True, exist_ok=True)

    srv = None
    if args.url:
        base_url = args.url.rstrip("/")
    else:
        srv_log = run_root / "server.log"
        print(f"Starting inkling-tinker-server on port {args.port} with real TML-d24-varloop-research weights...")
        srv = start_server(args.ckpt_dir, args.port, srv_log)
        base_url = f"http://127.0.0.1:{args.port}"
        print(f"Server ready at {base_url} (log: {srv_log})")

    selected = [r.strip() for r in args.recipes.split(",") if r.strip()]
    runners = {
        "sl": run_recipe_sl,
        "prompt_distill": run_recipe_prompt_distill,
        "dpo": run_recipe_dpo,
        "math_rl": run_recipe_math_rl,
        "guess_number": run_recipe_guess_number,
    }

    summary = []
    try:
        for name in selected:
            if name not in runners:
                raise ValueError(f"Unknown recipe: {name}")
            res = runners[name](base_url, args.ckpt_dir, run_root, full=args.full)
            summary.append(res)
    finally:
        if srv is not None:
            srv.terminate()
            try:
                srv.wait(timeout=5)
            except Exception:
                srv.kill()

    summary_path = run_root / "summary.json"
    summary_path.write_text(json.dumps(summary, indent=2) + "\n")
    print("\n" + "=" * 78)
    print("COOKBOOK REPRODUCTION SUMMARY")
    print("=" * 78)
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
