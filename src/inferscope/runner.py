"""Run one experiment from a RunCfg and build the results row."""

from __future__ import annotations

import dataclasses
import time
from pathlib import Path

from inferscope.config import RunCfg
from inferscope.env import collect_env, utc_timestamp
from inferscope.evaluate import run_eval
from inferscope.generation import decode_ids, encode_prompt
from inferscope.loaders import load_model, param_bytes
from inferscope.metrics.memory import track_peak_memory
from inferscope.metrics.quality import perplexity
from inferscope.metrics.timing import benchmark
from inferscope.modules.sampling_experiment import run_sampling_experiment


def _baseline_metrics(cfg: RunCfg, model, tokenizer, device: str) -> dict:
    # --- speed + memory: fixed prompt, always exactly max_new_tokens tokens ---
    prompt_ids = encode_prompt(tokenizer, cfg.bench.prompt, False, device)

    def run_once():
        _, timing = decode_ids(model, prompt_ids, cfg.bench.max_new_tokens, eos_id=None)
        return timing

    with track_peak_memory(device) as mem:
        speed = benchmark(run_once, warmup=cfg.bench.warmup, repeats=cfg.bench.repeats)

    metrics: dict = {
        "prompt_tokens": int(prompt_ids.shape[1]),
        "peak_gpu_memory_bytes": mem.peak_bytes,  # None on CPU
        **speed,
    }

    # --- quality ---
    if cfg.eval.enabled:
        text = Path(cfg.eval.perplexity_path).read_text(encoding="utf-8")
        metrics["perplexity"] = perplexity(
            model, tokenizer, text, device, max_tokens=cfg.eval.perplexity_max_tokens
        )
        metrics["quality"] = run_eval(model, tokenizer, device, cfg.eval)
    return metrics


def run_experiment(cfg: RunCfg) -> dict:
    env = collect_env()
    timestamp = utc_timestamp()

    t = time.perf_counter()
    model, tokenizer, device = load_model(cfg.model)
    load_s = time.perf_counter() - t

    metrics: dict = {"load_time_s": load_s, "weights_bytes": param_bytes(model)}
    if cfg.experiment == "sampling":
        metrics["sampling"] = run_sampling_experiment(
            model, tokenizer, device, cfg.sampling, cfg.eval
        )
    else:
        metrics.update(_baseline_metrics(cfg, model, tokenizer, device))

    return {
        "name": cfg.name,
        "experiment": cfg.experiment,
        "timestamp": timestamp,
        "device": device,
        "config": dataclasses.asdict(cfg),
        "env": env,
        "metrics": metrics,
    }
