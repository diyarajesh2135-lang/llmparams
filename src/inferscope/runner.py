"""Run one experiment from a RunCfg and build the results row."""

from __future__ import annotations

import dataclasses
import time
from pathlib import Path

from transformers import AutoConfig

from inferscope.analysis.formulas import bytes_per_param, count_params_meta, weight_bytes_formula
from inferscope.config import RunCfg
from inferscope.env import collect_env, utc_timestamp
from inferscope.evaluate import run_eval
from inferscope.generation import decode_ids, encode_prompt
from inferscope.loaders import load_model, param_bytes
from inferscope.metrics.memory import track_peak_memory
from inferscope.metrics.quality import perplexity
from inferscope.metrics.timing import benchmark
from inferscope.modules.batching import run_hf_batching
from inferscope.modules.kv_cache import run_kv_cache_experiment
from inferscope.modules.sampling_experiment import run_sampling_experiment
from inferscope.modules.speculative import run_speculative_experiment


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

    if cfg.experiment == "batching" and cfg.batching.engine == "vllm":
        # vLLM loads the model itself (and wants the whole GPU), so skip our HF load.
        from inferscope.modules.batching_vllm import run_vllm_batching

        return {
            "name": cfg.name, "experiment": cfg.experiment, "timestamp": timestamp,
            "device": "cuda", "config": dataclasses.asdict(cfg), "env": env,
            "metrics": {"batching": run_vllm_batching(cfg.model.name, cfg.batching)},
        }

    t = time.perf_counter()
    model, tokenizer, device = load_model(cfg.model)
    load_s = time.perf_counter() - t

    # Fresh config from the Hub/cache (not model.config, which carries quantization state).
    hf_config = AutoConfig.from_pretrained(cfg.model.name)
    dtype_name = str(model.dtype).replace("torch.", "")
    n_params = count_params_meta(hf_config)
    metrics: dict = {
        "load_time_s": load_s,
        "weights_bytes": param_bytes(model),  # sum(numel x element_size) of loaded weights
        "memory_footprint_bytes": model.get_memory_footprint(),  # HF's own count (+buffers)
        "dtype": dtype_name,
        "quant": cfg.model.quant,
        "n_params": n_params,  # logical parameter count, independent of quantization
        # parameters x bytes-per-parameter; compare with weights_bytes to see the gap
        "weights_bytes_formula": weight_bytes_formula(
            n_params, bytes_per_param(dtype_name, cfg.model.quant)
        ),
    }
    if cfg.experiment == "sampling":
        metrics["sampling"] = run_sampling_experiment(
            model, tokenizer, device, cfg.sampling, cfg.eval
        )
    elif cfg.experiment == "kv_cache":
        metrics["kv_cache"] = run_kv_cache_experiment(
            model, tokenizer, device, hf_config, cfg.kv_cache
        )
    elif cfg.experiment == "batching":
        metrics["batching"] = run_hf_batching(model, tokenizer, device, cfg.batching)
    elif cfg.experiment == "speculative":
        metrics["speculative"] = run_speculative_experiment(
            model, tokenizer, device, cfg.speculative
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
