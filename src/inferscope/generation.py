"""A hand-written greedy decode loop with per-step timing.

WHY not just call `model.generate()`? generate() hides the loop, so you can't see when the
first token appeared (TTFT) or how long each later step took (TPOT). Writing the loop
ourselves also makes the KV cache visible, and in Phase 2 this is exactly where our own
samplers plug in (replace the argmax).

Benchmarks of *library* speed (Phases 4-5) still use generate()/vLLM, as the spec says.
"""

from __future__ import annotations

import time
from typing import Callable

import torch
from transformers import DynamicCache

from inferscope.metrics.timing import GenTiming, sync


def encode_prompt(tokenizer, text: str, use_chat_template: bool, device: str) -> torch.Tensor:
    """Text -> input_ids tensor of shape (1, seq_len) on `device`."""
    if use_chat_template:
        # Instruct models were trained on a specific chat format; skipping it hurts quality.
        ids = tokenizer.apply_chat_template(
            [{"role": "user", "content": text}], add_generation_prompt=True, return_tensors="pt"
        )
    else:
        ids = tokenizer(text, return_tensors="pt").input_ids
    return ids.to(device)


def _pick(last_logits: torch.Tensor, choose, generated: list[int]) -> int:
    """last_logits has shape (1, vocab)."""
    if choose is None:
        return int(last_logits.argmax(dim=-1).item())
    return int(choose(last_logits[0], generated))


@torch.inference_mode()  # no autograd bookkeeping: less memory, a bit faster
def decode_ids(
    model,
    input_ids: torch.Tensor,
    max_new_tokens: int,
    eos_id: int | None = None,
    clock: Callable[[], float] = time.perf_counter,
    choose: Callable[[torch.Tensor, list[int]], int] | None = None,
) -> tuple[list[int], GenTiming]:
    """Decode with the KV cache. Returns (new token ids, timing).

    `choose(logits, generated_so_far) -> token_id` picks each token; it is where a
    `Sampler` plugs in. With `choose=None` we take the argmax, i.e. greedy decoding.

    Two phases:
    1. Prefill: one forward pass over the whole prompt. It builds the KV cache and gives
       the logits for the first new token. Its duration is the TTFT.
    2. Decode: feed ONLY the newest token plus the cache. Each step is cheap because past
       keys/values are reused instead of recomputed.

    If `eos_id` is None we always produce `max_new_tokens` (fair timing: every run does
    the same amount of work). If given, we stop at the first EOS (used for quality evals).
    """
    device = input_ids.device.type

    sync(device)
    t0 = clock()
    # We create the cache object ourselves and the model fills it in place. (Letting some
    # models return a legacy tuple cache is deprecated in transformers 4.55.)
    past = DynamicCache()
    out = model(input_ids=input_ids, past_key_values=past, use_cache=True)
    new_ids: list[int] = []
    token = _pick(out.logits[:, -1, :], choose, new_ids)  # .item() also forces a sync
    sync(device)
    ttft = clock() - t0

    new_ids.append(token)
    step_times: list[float] = []

    while len(new_ids) < max_new_tokens and token != eos_id:
        step_in = torch.tensor([[token]], device=input_ids.device)
        sync(device)
        t = clock()
        out = model(input_ids=step_in, past_key_values=past, use_cache=True)
        token = _pick(out.logits[:, -1, :], choose, new_ids)
        sync(device)
        step_times.append(clock() - t)
        new_ids.append(token)

    return new_ids, GenTiming(ttft_s=ttft, step_times_s=step_times)
