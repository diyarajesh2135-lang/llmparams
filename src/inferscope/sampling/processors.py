"""Logit transformations, written from scratch (no transformers imports).

Every function takes logits of shape (batch, vocab) and returns a NEW tensor. A removed
token gets logit -inf, so softmax gives it probability exactly 0 and the remaining tokens
are automatically renormalised. That is why filters can be chained: top-p after top-k
measures its probability mass over what top-k left behind.

Order used by `process_logits` (same as HuggingFace/vLLM):
    penalties -> temperature -> top-k -> top-p -> min-p -> softmax -> sample
"""

from __future__ import annotations

import torch

from inferscope.sampling.params import SamplingParams

NEG_INF = float("-inf")


def apply_temperature(logits: torch.Tensor, temperature: float) -> torch.Tensor:
    """Divide logits by T before softmax. T<1 -> peakier, T>1 -> flatter.

    softmax(z / T): dividing by a small T widens the gaps between logits, so the top token
    takes almost all the probability. T=0 would divide by zero; greedy is handled separately.
    """
    if temperature <= 0:
        raise ValueError("temperature must be > 0 here; use argmax for greedy")
    return logits / temperature


def apply_top_k(logits: torch.Tensor, k: int) -> torch.Tensor:
    """Keep the k highest logits, remove the rest. k=0 (or k >= vocab) = no-op.

    Ties with the k-th value are all kept, matching HuggingFace.
    """
    if k <= 0 or k >= logits.shape[-1]:
        return logits
    kth_value = torch.topk(logits, k, dim=-1).values[..., -1, None]
    return logits.masked_fill(logits < kth_value, NEG_INF)


def apply_top_p(logits: torch.Tensor, p: float) -> torch.Tensor:
    """Nucleus sampling: keep the smallest set of top tokens whose probability sums to >= p.

    Unlike top-k, the number of survivors adapts: a confident step may keep 1 token, an
    uncertain step may keep hundreds.

    How: sort descending, cumulative-sum the probabilities. A token is removed if the mass
    of the tokens ranked ABOVE it already reaches p (it wasn't needed to reach p). The top
    token has 0 mass above it, so it is always kept.
    """
    if not 0 < p <= 1:
        raise ValueError("p must be in (0, 1]")
    if p >= 1:
        return logits
    sorted_logits, sorted_idx = torch.sort(logits, descending=True, dim=-1)
    probs = torch.softmax(sorted_logits, dim=-1)
    mass_above = probs.cumsum(dim=-1) - probs
    remove_sorted = mass_above >= p
    # Map the "remove" flags from sorted order back to the original token order.
    remove = torch.zeros_like(remove_sorted).scatter(-1, sorted_idx, remove_sorted)
    return logits.masked_fill(remove, NEG_INF)


def apply_min_p(logits: torch.Tensor, min_p: float) -> torch.Tensor:
    """Remove tokens whose probability is below min_p x (probability of the best token).

    The threshold scales with the model's confidence: confident step -> high bar (few
    survivors); unsure step -> low bar (many survivors). Cheaper than top-p (no sort).
    """
    if min_p <= 0:
        return logits
    probs = torch.softmax(logits, dim=-1)
    threshold = min_p * probs.max(dim=-1, keepdim=True).values
    return logits.masked_fill(probs < threshold, NEG_INF)


def apply_repetition_penalty(
    logits: torch.Tensor, history_ids: torch.Tensor, penalty: float
) -> torch.Tensor:
    """CTRL repetition penalty over every token in `history_ids` (prompt + generated).

    Positive logit -> divide by penalty (smaller); negative logit -> multiply (more
    negative). Both make the token less likely. Applied once per distinct token, not per
    occurrence. Why the sign split: dividing a negative logit by 1.2 would make it LESS
    negative, i.e. more likely, the opposite of what we want.
    """
    if penalty == 1.0 or history_ids.shape[-1] == 0:
        return logits
    scores = torch.gather(logits, 1, history_ids)
    scores = torch.where(scores < 0, scores * penalty, scores / penalty)
    return logits.scatter(1, history_ids, scores)


def apply_frequency_presence(
    logits: torch.Tensor, generated_ids: torch.Tensor, frequency: float, presence: float
) -> torch.Tensor:
    """OpenAI-style additive penalties over the tokens generated so far.

    logit -= frequency * count(token) + presence * (count(token) > 0)
    Frequency grows with every repeat (discourages loops); presence is a one-off nudge
    towards new topics.
    """
    if (frequency == 0 and presence == 0) or generated_ids.shape[-1] == 0:
        return logits
    counts = torch.zeros_like(logits).scatter_add_(
        1, generated_ids, torch.ones_like(generated_ids, dtype=logits.dtype)
    )
    return logits - frequency * counts - presence * (counts > 0).to(logits.dtype)


def process_logits(
    logits: torch.Tensor,
    params: SamplingParams,
    prompt_ids: torch.Tensor,
    generated_ids: torch.Tensor,
    return_stages: bool = False,
):
    """Run the full pipeline. Returns final logits (and the per-stage logits if asked).

    `prompt_ids`/`generated_ids` have shape (batch, length). Repetition penalty looks at
    both; frequency/presence look at generated tokens only (as in the OpenAI API).
    In greedy mode (temperature 0) the filters are skipped: argmax is always inside any cut.
    """
    stages: dict[str, torch.Tensor] = {}
    x = logits
    x = apply_repetition_penalty(
        x, torch.cat([prompt_ids, generated_ids], dim=1), params.repetition_penalty
    )
    x = apply_frequency_presence(
        x, generated_ids, params.frequency_penalty, params.presence_penalty
    )
    stages["penalties"] = x
    if not params.is_greedy:
        x = apply_temperature(x, params.temperature)
        stages["temperature"] = x
        if params.top_k > 0:
            x = apply_top_k(x, params.top_k)
            stages["top_k"] = x
        if params.top_p < 1:
            x = apply_top_p(x, params.top_p)
            stages["top_p"] = x
        if params.min_p > 0:
            x = apply_min_p(x, params.min_p)
            stages["min_p"] = x
    return (x, stages) if return_stages else x


def sample_from_logits(
    logits: torch.Tensor, generator: torch.Generator | None = None
) -> torch.Tensor:
    """Draw one token per row from softmax(logits). Returns shape (batch,)."""
    probs = torch.softmax(logits, dim=-1)
    return torch.multinomial(probs, num_samples=1, generator=generator).squeeze(-1)
