"""Module 5 (vLLM side): the same batching measurement through vLLM's offline engine.

NOT runnable on a CPU/Windows machine, and NOT yet run anywhere: vLLM needs a CUDA GPU and is run
from a Colab notebook. I could not verify vLLM's API or T4 support here, so the calls below are
written from memory of vLLM's offline-inference interface (`LLM`, `SamplingParams`,
`llm.generate`) and must be checked against the version that gets installed. The vLLM version is
saved in the result row.

Memory is not comparable with the HF run: vLLM reserves `gpu_memory_utilization` of the GPU up
front for weights + KV cache blocks, so we record that setting instead of a peak.
"""

from __future__ import annotations

import statistics
from time import perf_counter

from inferscope.config import BatchingCfg
from inferscope.modules.batching import LIMITATION, build_prompts


def run_vllm_batching(model_name: str, cfg: BatchingCfg) -> dict:
    import vllm  # imported here so the rest of the project works without vLLM
    from vllm import LLM, SamplingParams

    llm = LLM(
        model=model_name, dtype="float16",
        gpu_memory_utilization=cfg.gpu_memory_utilization, max_model_len=cfg.max_model_len,
    )
    tokenizer = llm.get_tokenizer()

    def params(n_tokens: int):
        # temperature 0 = greedy; min_tokens + ignore_eos => every request makes n_tokens tokens
        return SamplingParams(temperature=0.0, max_tokens=n_tokens, min_tokens=n_tokens,
                              ignore_eos=True)

    def timed(prompts: list[str], n_tokens: int):
        t0 = perf_counter()
        outs = llm.generate(prompts, params(n_tokens), use_tqdm=False)
        dt = perf_counter() - t0  # generate() returns only when every request is finished
        return sum(len(o.outputs[0].token_ids) for o in outs) // len(outs), dt

    cells = []
    for n in cfg.concurrency:
        prompts = [
            tokenizer.apply_chat_template([{"role": "user", "content": t}],
                                          add_generation_prompt=True, tokenize=False)
            if cfg.use_chat_template else t
            for t in build_prompts(cfg, n)
        ]
        for _ in range(cfg.warmup):
            timed(prompts, cfg.max_new_tokens)
        ttfts, totals, produced = [], [], 0
        for _ in range(cfg.repeats):
            _, t1 = timed(prompts, 1)
            produced, t = timed(prompts, cfg.max_new_tokens)
            ttfts.append(t1)
            totals.append(t)
        ttft, total = statistics.median(ttfts), statistics.median(totals)
        cells.append({
            "concurrency": n, "tokens_per_request": produced, "total_tokens": n * produced,
            "batch_latency_s": total, "ttft_s": ttft,
            "tpot_s": (total - ttft) / (produced - 1) if produced > 1 else None,
            "tokens_per_s": n * produced / total, "peak_gpu_memory_bytes": None,
            "raw": {"ttft_s": ttfts, "batch_latency_s": totals},
        })
    return {
        "engine": "vllm", "mode": "continuous batching (vLLM offline engine)",
        "vllm_version": vllm.__version__, "max_new_tokens": cfg.max_new_tokens,
        "gpu_memory_utilization": cfg.gpu_memory_utilization, "max_model_len": cfg.max_model_len,
        "limitation": LIMITATION, "cells": cells,
    }
