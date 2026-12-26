"""A hand-written greedy decode loop with per-step timing.

WHY not just call `model.generate()`? generate() hides the loop, so you can't see when the
first token appeared (TTFT) or how long each later step took (TPOT). Writing the loop
ourselves also makes the KV cache visible, and in Phase 2 this is exactly where our own
samplers plug in (replace the argmax).

Benchmarks of *library* speed (Phases 4-5) still use generate()/vLLM, as the spec says.
"""

from __future__ import annotations

import inspect
import time
from typing import Callable, Iterator

import torch
from transformers import DynamicCache

from inferscope.metrics.timing import GenTiming, sync

# Overrides so HF `generate()` does plain greedy decoding. Qwen's generation_config ships a
# repetition penalty and sampling defaults; without this two runs may not be comparable.
GREEDY = {
    "do_sample": False, "temperature": None, "top_p": None, "top_k": None,
    "repetition_penalty": 1.0,
}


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


def _forward_kwargs(model) -> dict:
    """Ask the model for logits of the LAST position only, if it supports that.

    A normal forward pass returns logits for every prompt position: (seq, vocab). For a
    4k-token prompt and a 150k vocabulary that is over 1 GB of fp16 we never use. Newer
    transformers models accept `logits_to_keep=1` (generate() does the same).
    """
    if "logits_to_keep" in inspect.signature(model.forward).parameters:
        return {"logits_to_keep": 1}
    return {}


@torch.inference_mode()  # no autograd bookkeeping: less memory, a bit faster
def decode_ids(
    model,
    input_ids: torch.Tensor,
    max_new_tokens: int,
    eos_id: int | None = None,
    clock: Callable[[], float] = time.perf_counter,
    choose: Callable[[torch.Tensor, list[int]], int] | None = None,
    use_cache: bool = True,
    cache: DynamicCache | None = None,
) -> tuple[list[int], GenTiming]:
    """Decode token by token. Returns (new token ids, timing).

    `choose(logits, generated_so_far) -> token_id` picks each token; it is where a
    `Sampler` plugs in. With `choose=None` we take the argmax, i.e. greedy decoding.

    With the KV cache (default) there are two phases:
    1. Prefill: one forward pass over the whole prompt. It builds the KV cache and gives
       the logits for the first new token. Its duration is the TTFT.
    2. Decode: feed ONLY the newest token plus the cache. Each step is cheap because past
       keys/values are reused instead of recomputed.

    With `use_cache=False` every step re-feeds the ENTIRE sequence (prompt + everything
    generated so far) and recomputes all keys/values: step cost grows with length. This
    exists to measure what the cache saves (KV cache lab); results are not meant to be
    used for anything else.

    `cache` lets the caller pass in (and afterwards inspect) the DynamicCache.
    If `eos_id` is None we always produce `max_new_tokens` (fair timing: every run does
    the same amount of work). If given, we stop at the first EOS (used for quality evals).
    """
    device = input_ids.device.type
    extra = _forward_kwargs(model)
    # We create the cache object ourselves and the model fills it in place. (Letting some
    # models return a legacy tuple cache is deprecated in transformers 4.55.)
    past = (cache if cache is not None else DynamicCache()) if use_cache else None
    new_ids: list[int] = []

    def forward(ids: torch.Tensor):
        if use_cache:
            return model(input_ids=ids, past_key_values=past, use_cache=True, **extra)
        return model(input_ids=ids, use_cache=False, **extra)

    sync(device)
    t0 = clock()
    out = forward(input_ids)
    token = _pick(out.logits[:, -1, :], choose, new_ids)  # .item() also forces a sync
    sync(device)
    ttft = clock() - t0

    new_ids.append(token)
    step_times: list[float] = []

    while len(new_ids) < max_new_tokens and token != eos_id:
        if use_cache:
            step_in = torch.tensor([[token]], device=input_ids.device)
        else:
            gen = torch.tensor([new_ids], device=input_ids.device)
            step_in = torch.cat([input_ids, gen], dim=1)
        sync(device)
        t = clock()
        out = forward(step_in)
        token = _pick(out.logits[:, -1, :], choose, new_ids)
        sync(device)
        step_times.append(clock() - t)
        new_ids.append(token)

    return new_ids, GenTiming(ttft_s=ttft, step_times_s=step_times)


@torch.inference_mode()
def iter_decode(
    model, input_ids: torch.Tensor, max_new_tokens: int, eos_id: int | None = None
) -> Iterator[int]:
    """Greedy decode that YIELDS each token as soon as it is known (for streaming servers).

    Same loop as `decode_ids` (prefill, then one cached step per token) minus the timing, so
    a server can send each token to the client immediately instead of waiting for the end.
    A test checks it produces exactly the tokens `decode_ids` does.
    """
    extra = _forward_kwargs(model)
    past = DynamicCache()
    out = model(input_ids=input_ids, past_key_values=past, use_cache=True, **extra)
    for produced in range(1, max_new_tokens + 1):
        token = int(out.logits[:, -1, :].argmax(dim=-1).item())
        yield token
        if token == eos_id or produced == max_new_tokens:
            return
        step_in = torch.tensor([[token]], device=input_ids.device)
        out = model(input_ids=step_in, past_key_values=past, use_cache=True, **extra)
