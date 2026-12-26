"""Module 5: batching. N concurrent requests served together as ONE batch.

HF `generate()` does STATIC batching: the N prompts are left-padded to the same length and
decoded in lock-step, so every request finishes only when the whole batch does. vLLM does
CONTINUOUS batching (see batching_vllm.py): finished requests leave and new ones join at every
step. We measure both the same way so the numbers are comparable:

- every request generates EXACTLY `max_new_tokens` tokens (EOS ignored), so work is identical;
- "TTFT" = time to run the batch with max_new_tokens=1 (prefill + first token for all N);
- "latency" = time for the whole batch (all requests finish together under static batching);
- throughput = total generated tokens / batch time.
Because all requests are equal length, this experiment does NOT show continuous batching's main
advantage (reusing slots of short requests); it shows batch scaling. That limit is written into
the result so nobody reads more into it.
"""

from __future__ import annotations

import statistics
from time import perf_counter

import torch

from inferscope.config import BatchingCfg
from inferscope.evaluate import format_prompt, load_eval_set
from inferscope.generation import GREEDY
from inferscope.metrics.memory import track_peak_memory
from inferscope.metrics.timing import sync

LIMITATION = (
    "All requests generate the same number of tokens and arrive together, so this measures batch "
    "scaling, not continuous batching's benefit for mixed-length traffic."
)


def build_prompts(cfg: BatchingCfg, n: int) -> list[str]:
    """First n prompts of a fixed round-robin mix of factual / extraction / open items.

    The order is fixed, so the batch of 4 is the first 4 prompts of the batch of 8, etc.
    Different lengths in one batch is what creates padding waste.
    """
    by_cat: dict[str, list[str]] = {}
    for item in load_eval_set(cfg.eval_path):
        text = item["prompt"] if item["category"] == "open" else format_prompt(
            item, cfg.use_chat_template
        )
        by_cat.setdefault(item["category"], []).append(text)
    cats = sorted(by_cat)
    mixed = []
    for i in range(max(len(v) for v in by_cat.values())):
        for c in cats:
            if i < len(by_cat[c]):
                mixed.append(by_cat[c][i])
    return [mixed[i % len(mixed)] for i in range(n)]


def to_chat_text(tokenizer, text: str, use_chat_template: bool) -> str:
    if not use_chat_template:
        return text
    return tokenizer.apply_chat_template(
        [{"role": "user", "content": text}], add_generation_prompt=True, tokenize=False
    )


def tokenize_batch(tokenizer, texts: list[str], use_chat_template: bool, device: str) -> dict:
    """LEFT-pad to a common length. Decoder-only models continue from the LAST position, so the
    padding must sit on the left or the new tokens would be generated after pad tokens."""
    tokenizer.padding_side = "left"
    if tokenizer.pad_token_id is None:  # e.g. GPT-2 has none; any id works because it is masked
        tokenizer.pad_token = tokenizer.eos_token
    chat = [to_chat_text(tokenizer, t, use_chat_template) for t in texts]
    enc = tokenizer(
        chat, return_tensors="pt", padding=True, add_special_tokens=not use_chat_template
    )
    return {k: v.to(device) for k, v in enc.items()}


def timed_batch_generate(model, tokenizer, batch: dict, max_new_tokens: int, device: str):
    """Greedy-generate for the whole batch. Returns (tokens produced per row, seconds)."""
    kwargs = dict(
        GREEDY, max_new_tokens=max_new_tokens, min_new_tokens=max_new_tokens,  # min => ignore EOS
        pad_token_id=tokenizer.pad_token_id, **batch,
    )
    sync(device)
    t0 = perf_counter()
    with torch.inference_mode():
        out = model.generate(**kwargs)
    sync(device)
    return out.shape[1] - batch["input_ids"].shape[1], perf_counter() - t0


def _median(xs: list[float]) -> float:
    return statistics.median(xs)


def cell_from_times(n: int, max_new: int, prompt_info: dict, ttfts: list, totals: list,
                    produced: int, peak: int | None) -> dict:
    """Turn raw timings of one concurrency level into the reported numbers."""
    ttft, total = _median(ttfts), _median(totals)
    return {
        "concurrency": n,
        "tokens_per_request": produced,
        "total_tokens": n * produced,
        "batch_latency_s": total,  # every request finishes when the batch does
        "ttft_s": ttft,
        "tpot_s": (total - ttft) / (produced - 1) if produced > 1 else None,
        "tokens_per_s": n * produced / total,
        "peak_gpu_memory_bytes": peak,
        **prompt_info,
        "raw": {"ttft_s": ttfts, "batch_latency_s": totals},
    }


def run_hf_batching(model, tokenizer, device: str, cfg: BatchingCfg) -> dict:
    cells: list[dict] = []
    for n in cfg.concurrency:
        texts = build_prompts(cfg, n)
        batch = tokenize_batch(tokenizer, texts, cfg.use_chat_template, device)
        real = int(batch["attention_mask"].sum())
        padded = int(batch["attention_mask"].numel())
        prompt_info = {
            "padded_prompt_tokens": padded, "real_prompt_tokens": real,
            "padding_fraction": 1 - real / padded,
        }
        try:
            with track_peak_memory(device) as mem:
                for _ in range(cfg.warmup):
                    timed_batch_generate(model, tokenizer, batch, cfg.max_new_tokens, device)
                ttfts, totals = [], []
                for _ in range(cfg.repeats):
                    _, t1 = timed_batch_generate(model, tokenizer, batch, 1, device)
                    produced, t = timed_batch_generate(
                        model, tokenizer, batch, cfg.max_new_tokens, device
                    )
                    ttfts.append(t1)
                    totals.append(t)
        except torch.cuda.OutOfMemoryError:
            torch.cuda.empty_cache()
            cells.append({"concurrency": n, "error": "CUDA out of memory"})
            break  # larger batches would fail too
        cells.append(cell_from_times(n, cfg.max_new_tokens, prompt_info, ttfts, totals,
                                     produced, mem.peak_bytes))
    return {
        "engine": "hf", "mode": "static batching (generate)",
        "max_new_tokens": cfg.max_new_tokens, "limitation": LIMITATION, "cells": cells,
    }


def collect(rows: list[dict]) -> dict[str, dict]:
    """engine name -> its 'batching' metrics, from result rows (later rows replace earlier)."""
    by_engine = {}
    for r in rows:
        b = r["metrics"].get("batching")
        if b is not None:
            by_engine[b["engine"]] = b
    if not by_engine:
        raise ValueError("no batching results in the given rows")
    return by_engine


def render_comparison(rows: list[dict]) -> str:
    engines = collect(rows)
    names = sorted(engines)
    levels = sorted({c["concurrency"] for e in engines.values() for c in e["cells"]})

    def cell(e, n):
        return next((c for c in engines[e]["cells"] if c["concurrency"] == n), None)

    both = {"hf", "vllm"} <= set(names)
    head = "| concurrency | " + " | ".join(f"{e} tok/s | {e} latency s | {e} TTFT s" for e in names)
    lines = [head + (" | vllm / hf tok/s |" if both else " |"),
             "|" + "---|" * (1 + 3 * len(names) + (1 if both else 0))]
    for n in levels:
        parts = [str(n)]
        for e in names:
            c = cell(e, n)
            if c is None or "error" in c:
                parts += [c["error"] if c else "n/a", "-", "-"]
            else:
                parts += [f"{c['tokens_per_s']:.1f}", f"{c['batch_latency_s']:.2f}",
                          f"{c['ttft_s']:.3f}"]
        if both:
            h, v = cell("hf", n), cell("vllm", n)
            ok = h and v and "error" not in h and "error" not in v
            parts.append(f"{v['tokens_per_s'] / h['tokens_per_s']:.2f}x" if ok else "n/a")
        lines.append("| " + " | ".join(parts) + " |")
    notes = [f"{e}: {engines[e]['mode']}" for e in names]
    return "\n".join(lines + ["", *notes, "Note: " + LIMITATION])
