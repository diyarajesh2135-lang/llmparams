"""Generate text while recording the token-probability trace."""

from __future__ import annotations

from inferscope.generation import decode_ids, encode_prompt
from inferscope.sampling.params import SamplingParams
from inferscope.sampling.sampler import Sampler, StepTrace


def trace_generation(
    model, tokenizer, device: str, prompt: str, params: SamplingParams,
    max_new_tokens: int = 20, seed: int | None = 0, use_chat_template: bool = False,
    top_n: int = 10,
) -> tuple[str, list[StepTrace]]:
    """Return (generated text, per-step trace). Stops early at the EOS token."""
    ids = encode_prompt(tokenizer, prompt, use_chat_template, device)
    sampler = Sampler(
        params, ids[0].tolist(), tokenizer=tokenizer, seed=seed, record=True, top_n=top_n
    )
    new_ids, _ = decode_ids(
        model, ids, max_new_tokens, eos_id=tokenizer.eos_token_id, choose=sampler
    )
    return tokenizer.decode(new_ids, skip_special_tokens=True), sampler.trace
