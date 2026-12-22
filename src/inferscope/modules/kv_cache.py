"""Module 3: KV cache lab.

Two experiments:

1. context_scaling - for each context length: how big is the KV cache (measured vs the
   formula), how long does prefill take (TTFT), how long does a decode step take (TPOT)
   and what is the peak GPU memory?
2. cache_on_off - generate the same text with and without the cache and record the time
   of EVERY decode step, to show how step cost grows with length when nothing is cached.
"""

from __future__ import annotations

import math
import statistics

import torch
from transformers import DynamicCache

from inferscope.analysis.formulas import kv_cache_bytes_formula, kv_shape_from_config
from inferscope.config import KvCacheCfg
from inferscope.generation import decode_ids
from inferscope.loaders import param_bytes
from inferscope.metrics.memory import kv_cache_bytes, track_peak_memory

FILLER = "The quick brown fox jumps over the lazy dog while the sun sets over the quiet hills. "


def make_context_ids(tokenizer, length: int, device: str) -> torch.Tensor:
    """A prompt of EXACTLY `length` tokens (filler text repeated), shape (1, length).

    The content is irrelevant for memory and speed; only the length matters.
    """
    base = tokenizer(FILLER).input_ids
    ids = (base * math.ceil(length / len(base)))[:length]
    return torch.tensor([ids], device=device)


def _median(xs: list[float]) -> float:
    return statistics.median(xs)


def _max_positions(hf_config) -> int | None:
    return getattr(hf_config, "max_position_embeddings", None)


def run_context_scaling(model, tokenizer, device: str, hf_config, cfg: KvCacheCfg) -> list[dict]:
    shape = kv_shape_from_config(hf_config)
    elem = torch.empty((), dtype=model.dtype).element_size()
    mha_shape = type(shape)(shape.layers, hf_config.num_attention_heads, shape.head_dim)
    limit = _max_positions(hf_config)
    rows: list[dict] = []

    for length in cfg.context_lengths:
        if limit is not None and length + cfg.decode_tokens > limit:
            rows.append({"context_length": length, "skipped": f"exceeds model limit {limit}"})
            continue
        ids = make_context_ids(tokenizer, length, device)
        try:
            ttfts, tpots, peaks = [], [], []
            cache_measured = seq_len = None
            for i in range(cfg.warmup + cfg.repeats):
                cache = DynamicCache()
                with track_peak_memory(device) as mem:
                    _, timing = decode_ids(model, ids, cfg.decode_tokens, eos_id=None, cache=cache)
                if i < cfg.warmup:
                    continue  # warmup runs are discarded
                ttfts.append(timing.ttft_s)
                tpots.append(timing.tpot_s)
                peaks.append(mem.peak_bytes)
                cache_measured = kv_cache_bytes(cache)  # deterministic, same every repeat
                seq_len = cache.get_seq_length()
        except torch.cuda.OutOfMemoryError:
            rows.append({"context_length": length, "oom": True})
            torch.cuda.empty_cache()
            break  # longer contexts will not fit either

        formula = kv_cache_bytes_formula(shape, seq_len, elem)
        rows.append(
            {
                "context_length": length,
                "cache_seq_len": seq_len,  # = prompt + generated tokens that were fed back
                "kv_cache_bytes_measured": cache_measured,
                "kv_cache_bytes_formula": formula,
                "measured_over_formula": cache_measured / formula,
                # What the cache would cost WITHOUT grouped-query attention (formula only).
                "kv_cache_bytes_formula_if_mha": kv_cache_bytes_formula(mha_shape, seq_len, elem),
                "ttft_s": _median(ttfts),
                "tpot_s": _median(tpots),
                "peak_gpu_memory_bytes": None if peaks[0] is None else max(peaks),
            }
        )
    return rows


def run_cache_on_off(model, tokenizer, device: str, cfg: KvCacheCfg) -> dict:
    ids = make_context_ids(tokenizer, cfg.nocache_prompt_tokens, device)
    out: dict = {
        "prompt_tokens": cfg.nocache_prompt_tokens,
        "new_tokens": cfg.nocache_new_tokens,
    }
    tokens_by_mode: dict[bool, list[int]] = {}
    for use_cache in (True, False):
        steps_per_run, ttfts = [], []
        for i in range(cfg.warmup + cfg.nocache_repeats):
            new_ids, timing = decode_ids(
                model, ids, cfg.nocache_new_tokens, eos_id=None, use_cache=use_cache
            )
            if i < cfg.warmup:
                continue
            steps_per_run.append(timing.step_times_s)
            ttfts.append(timing.ttft_s)
            tokens_by_mode[use_cache] = new_ids
        # Median of each decode step across repeats (step k vs step k, not a global median).
        per_step = [_median(col) for col in zip(*steps_per_run, strict=False)]
        out["with_cache" if use_cache else "without_cache"] = {
            "ttft_s": _median(ttfts),
            "step_times_s": per_step,
            "total_decode_s": sum(per_step),
        }

    a, b = tokens_by_mode[True], tokens_by_mode[False]
    out["outputs_identical"] = a == b
    pairs = enumerate(zip(a, b, strict=False))
    out["first_divergence"] = next((i for i, (x, y) in pairs if x != y), None)
    for key in ("with_cache", "without_cache"):
        steps = out[key]["step_times_s"]
        k = max(1, len(steps) // 10)
        out[key]["mean_first_10pct_s"] = sum(steps[:k]) / k
        out[key]["mean_last_10pct_s"] = sum(steps[-k:]) / k
        out[key]["last_over_first"] = out[key]["mean_last_10pct_s"] / out[key]["mean_first_10pct_s"]
    return out


def run_kv_cache_experiment(model, tokenizer, device: str, hf_config, cfg: KvCacheCfg) -> dict:
    shape = kv_shape_from_config(hf_config)
    return {
        "model_shape": {
            "layers": shape.layers,
            "kv_heads": shape.kv_heads,
            "attention_heads": hf_config.num_attention_heads,
            "head_dim": shape.head_dim,
            "dtype": str(model.dtype),
        },
        "weights_bytes": param_bytes(model),
        "context_scaling": run_context_scaling(model, tokenizer, device, hf_config, cfg),
        "cache_on_off": run_cache_on_off(model, tokenizer, device, cfg),
    }


# ---------------------------------------------------------------- reporting

MIB = 2**20


def render_summary(kv: dict) -> str:
    """Markdown tables + plain sentences, built only from the measured values."""
    s = kv["model_shape"]
    lines = [
        f"Model: {s['layers']} layers, {s['kv_heads']} KV heads "
        f"({s['attention_heads']} attention heads), head_dim {s['head_dim']}, {s['dtype']}.",
        "",
        "| context | cache seq len | KV measured MiB | KV formula MiB | measured/formula "
        "| KV if no GQA MiB (formula) | TTFT s | TPOT ms | peak GPU GiB |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for r in kv["context_scaling"]:
        if "kv_cache_bytes_measured" not in r:
            note = r.get("skipped") or ("out of memory" if r.get("oom") else "no data")
            lines.append(f"| {r['context_length']} | - | - | - | - | - | - | - | {note} |")
            continue
        peak = r["peak_gpu_memory_bytes"]
        peak_txt = "n/a (CPU)" if peak is None else f"{peak / 2**30:.3f}"
        lines.append(
            f"| {r['context_length']} | {r['cache_seq_len']} "
            f"| {r['kv_cache_bytes_measured'] / MIB:.2f} | {r['kv_cache_bytes_formula'] / MIB:.2f} "
            f"| {r['measured_over_formula']:.4f} "
            f"| {r['kv_cache_bytes_formula_if_mha'] / MIB:.2f} | {r['ttft_s']:.4f} "
            f"| {r['tpot_s'] * 1000:.2f} | {peak_txt} |"
        )
    oo = kv["cache_on_off"]
    w, wo = oo["with_cache"], oo["without_cache"]
    lines += [
        "",
        f"- With the cache, decode steps took {w['mean_first_10pct_s'] * 1000:.2f} ms at the start "
        f"and {w['mean_last_10pct_s'] * 1000:.2f} ms at the end ({w['last_over_first']:.2f}x).",
        f"- Without the cache they took {wo['mean_first_10pct_s'] * 1000:.2f} ms at the start and "
        f"{wo['mean_last_10pct_s'] * 1000:.2f} ms at the end ({wo['last_over_first']:.2f}x).",
        f"- Total decode time for {oo['new_tokens']} tokens: {w['total_decode_s']:.3f} s with the "
        f"cache vs {wo['total_decode_s']:.3f} s without.",
        "- Greedy outputs identical with and without cache: "
        + ("yes." if oo["outputs_identical"] else f"NO (first difference at token "
           f"{oo['first_divergence']}; small numeric differences can flip an argmax)."),
    ]
    return "\n".join(lines)
