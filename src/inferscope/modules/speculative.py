"""Module 4: speculative decoding with HuggingFace assisted generation.

Idea: a small DRAFT model guesses the next k tokens cheaply; the big TARGET model checks all k
guesses in ONE forward pass and keeps the longest correct prefix (plus one token of its own).
With greedy decoding the output is provably the same as the target alone, only faster when the
draft guesses well. So we measure two things per prompt type and per k:
  - speed-up (target alone vs target + draft), and
  - acceptance rate (what fraction of drafted tokens the target accepted).

HF does not return acceptance statistics, so we record them by wrapping the one method HF calls
after every round: `AssistedCandidateGenerator.update_candidate_strategy(input_ids, scores,
num_matches)`. `scores` holds candidate_length + 1 positions, so drafted = scores.shape[1] - 1.
(Verified in transformers 4.55.3 `generation/utils.py::_assisted_decoding`.)
"""

from __future__ import annotations

import statistics
from contextlib import contextmanager
from time import perf_counter

import torch

from inferscope.config import ModelCfg, SpecCfg
from inferscope.evaluate import format_prompt, load_eval_set
from inferscope.generation import encode_prompt
from inferscope.loaders import load_model, param_bytes
from inferscope.metrics.timing import sync

# Overrides so both modes decode plain greedy. Qwen's generation_config ships a repetition
# penalty and sampling defaults; without this we would compare two differently-configured runs.
GREEDY = {
    "do_sample": False, "temperature": None, "top_p": None, "top_k": None,
    "repetition_penalty": 1.0,
}


@contextmanager
def record_rounds():
    """Collect (drafted, accepted) for every draft-and-verify round while active."""
    from transformers.generation.candidate_generator import AssistedCandidateGenerator

    rounds: list[tuple[int, int]] = []
    original = AssistedCandidateGenerator.update_candidate_strategy

    def patched(self, input_ids, scores, num_matches):
        rounds.append((int(scores.shape[1]) - 1, int(num_matches)))
        return original(self, input_ids, scores, num_matches)

    AssistedCandidateGenerator.update_candidate_strategy = patched
    try:
        yield rounds
    finally:
        AssistedCandidateGenerator.update_candidate_strategy = original


def configure_draft(draft, k: int) -> None:
    """Make the draft propose exactly k tokens per round.

    HF reads these from the ASSISTANT's generation_config. By default it also stops drafting
    early when the draft is unsure (confidence threshold 0.4) and may adapt k; we switch both
    off so "k" means what it says and runs are comparable.
    """
    gc = draft.generation_config
    gc.num_assistant_tokens = k
    gc.num_assistant_tokens_schedule = "constant"
    gc.assistant_confidence_threshold = 0.0


def timed_generate(model, ids: torch.Tensor, max_new_tokens: int, device: str, draft=None):
    """Greedy-generate once. Returns (new token ids as list, seconds)."""
    kwargs = dict(GREEDY, max_new_tokens=max_new_tokens, attention_mask=torch.ones_like(ids))
    if draft is not None:
        kwargs["assistant_model"] = draft
    sync(device)
    t0 = perf_counter()
    with torch.inference_mode():
        out = model.generate(ids, **kwargs)
    sync(device)
    return out[0, ids.shape[1]:].tolist(), perf_counter() - t0


def build_prompts(cfg: SpecCfg) -> dict[str, list[str]]:
    """Prompt types = eval-set categories (factual / extraction / open), first N of each."""
    by_cat: dict[str, list[str]] = {}
    for item in load_eval_set(cfg.eval_path):
        cat = item["category"]
        if len(by_cat.setdefault(cat, [])) >= cfg.prompts_per_type:
            continue
        text = item["prompt"] if cat == "open" else format_prompt(item, cfg.use_chat_template)
        by_cat[cat].append(text)
    return by_cat


def summarize_rounds(rounds: list[tuple[int, int]]) -> dict:
    drafted = sum(d for d, _ in rounds)
    accepted = sum(a for _, a in rounds)
    n = len(rounds)
    return {
        "rounds": n,
        "drafted": drafted,
        "accepted": accepted,
        "acceptance_rate": accepted / drafted if drafted else None,
        # every round also yields one token from the target itself, hence + n
        "tokens_per_target_pass": (accepted + n) / n if n else None,
    }


def measure_prompt(model, draft, ids, cfg: SpecCfg, device: str, k: int) -> dict:
    """Baseline vs speculative for ONE prompt: median time of cfg.repeats runs each."""
    base_times, spec_times = [], []
    base_ids = spec_ids = None
    rounds_all: list[tuple[int, int]] = []
    for _ in range(cfg.repeats):
        base_ids, t = timed_generate(model, ids, cfg.max_new_tokens, device)
        base_times.append(t)
        with record_rounds() as rounds:
            spec_ids, t = timed_generate(model, ids, cfg.max_new_tokens, device, draft)
        spec_times.append(t)
        rounds_all = rounds  # identical every repeat under greedy; keep the last
    return {
        "new_tokens": len(base_ids),
        "baseline_s": statistics.median(base_times),
        "spec_s": statistics.median(spec_times),
        "identical": base_ids == spec_ids,
        **summarize_rounds(rounds_all),
    }


def aggregate(items: list[dict]) -> dict:
    """Combine per-prompt rows of one (prompt type, k) cell."""
    base_t = sum(i["baseline_s"] for i in items)
    spec_t = sum(i["spec_s"] for i in items)
    tokens = sum(i["new_tokens"] for i in items)
    drafted = sum(i["drafted"] for i in items)
    accepted = sum(i["accepted"] for i in items)
    rounds = sum(i["rounds"] for i in items)
    return {
        "n_prompts": len(items),
        "new_tokens": tokens,
        "baseline_tokens_per_s": tokens / base_t,
        "spec_tokens_per_s": tokens / spec_t,
        "speedup": base_t / spec_t,
        "speedup_per_prompt_median": statistics.median(
            i["baseline_s"] / i["spec_s"] for i in items
        ),
        "acceptance_rate": accepted / drafted if drafted else None,
        "tokens_per_target_pass": (accepted + rounds) / rounds if rounds else None,
        "identical_fraction": sum(i["identical"] for i in items) / len(items),
    }


def run_speculative_experiment(model, tokenizer, device: str, cfg: SpecCfg) -> dict:
    draft, draft_tok, _ = load_model(
        ModelCfg(name=cfg.draft_model, dtype=cfg.draft_dtype, device=device)
    )
    if draft_tok.get_vocab() != tokenizer.get_vocab():
        raise ValueError("draft and target must share a tokenizer/vocabulary")

    prompts = build_prompts(cfg)
    encoded = {
        t: [encode_prompt(tokenizer, p, cfg.use_chat_template, device) for p in ps]
        for t, ps in prompts.items()
    }
    # Warm-up (CUDA kernels, allocator) on the first prompt, results discarded.
    first = next(iter(encoded.values()))[0]
    configure_draft(draft, cfg.num_draft_tokens[0])
    for _ in range(cfg.warmup):
        timed_generate(model, first, cfg.max_new_tokens, device)
        timed_generate(model, first, cfg.max_new_tokens, device, draft)

    cells = []
    for k in cfg.num_draft_tokens:
        configure_draft(draft, k)
        for ptype, id_list in encoded.items():
            items = [measure_prompt(model, draft, ids, cfg, device, k) for ids in id_list]
            cells.append({"prompt_type": ptype, "k": k, **aggregate(items), "per_prompt": items})
    return {
        "draft_model": cfg.draft_model,
        "draft_weights_bytes": param_bytes(draft),
        "target_weights_bytes": param_bytes(model),
        "max_new_tokens": cfg.max_new_tokens,
        "cells": cells,
    }


def render_table(result: dict) -> str:
    def f(x, spec):
        return "n/a" if x is None else format(x, spec)

    lines = [
        f"Draft: {result['draft_model']}. Greedy decoding, "
        f"up to {result['max_new_tokens']} new tokens.",
        "",
        "| prompt type | k | speed-up | acceptance | tokens / target pass "
        "| base tok/s | spec tok/s | identical output |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for c in result["cells"]:
        lines.append(
            f"| {c['prompt_type']} | {c['k']} | {c['speedup']:.2f}x | "
            f"{f(c['acceptance_rate'], '.1%')} | {f(c['tokens_per_target_pass'], '.2f')} | "
            f"{c['baseline_tokens_per_s']:.1f} | {c['spec_tokens_per_s']:.1f} | "
            f"{c['identical_fraction']:.0%} (n={c['n_prompts']}) |"
        )
    return "\n".join(lines)
