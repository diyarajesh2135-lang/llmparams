"""A Sampler turns one step's logits into a token id, and can record what it considered.

It plugs into `decode_ids(..., choose=sampler)`: the decode loop asks `sampler(logits,
generated_so_far)` for the next token instead of calling argmax.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import torch

from inferscope.sampling.params import SamplingParams
from inferscope.sampling.processors import process_logits, sample_from_logits

# Filters in the order they are applied; used to say WHICH one removed a token.
FILTER_STAGES = ("top_k", "top_p", "min_p")


@dataclass
class Candidate:
    """One token the model considered at a step."""

    token_id: int
    text: str
    prob: float  # probability after penalties + temperature, BEFORE any cut
    final_prob: float  # probability actually sampled from (0 if cut, renormalised if kept)
    kept: bool  # survived every filter
    cut_by: str | None  # first filter that removed it: "top_k" | "top_p" | "min_p"
    chosen: bool
    rank: int  # 1 = most likely


@dataclass
class StepTrace:
    step: int
    chosen_id: int
    chosen_text: str
    chosen_rank: int  # rank of the chosen token by `prob` (1 = it was the most likely)
    candidates: list[Candidate] = field(default_factory=list)  # top-N by prob (+ chosen)
    n_kept: int = 0  # how many tokens in the WHOLE vocab survived the filters


class Sampler:
    def __init__(
        self,
        params: SamplingParams,
        prompt_ids: list[int],
        tokenizer=None,
        seed: int | None = None,
        record: bool = False,
        top_n: int = 10,
    ) -> None:
        self.params = params
        self.prompt_ids = list(prompt_ids)
        self.tokenizer = tokenizer
        self.seed = seed
        self.record = record
        self.top_n = top_n
        self.trace: list[StepTrace] = []
        self._generator: torch.Generator | None = None

    def _get_generator(self, device: torch.device) -> torch.Generator | None:
        # Own generator => reproducible for a given seed and independent of global RNG state.
        # (A CUDA tensor needs a CUDA generator, so it is created on first use.)
        if self.seed is None:
            return None
        if self._generator is None:
            self._generator = torch.Generator(device=device).manual_seed(self.seed)
        return self._generator

    def _text(self, token_id: int) -> str:
        if self.tokenizer is None:
            return str(token_id)
        return self.tokenizer.decode([token_id])

    def __call__(self, logits: torch.Tensor, generated: list[int]) -> int:
        """logits: shape (vocab,). generated: token ids produced so far."""
        device = logits.device
        x = logits.float().unsqueeze(0)  # softmax in fp32: fp16 would lose precision
        prompt = torch.tensor([self.prompt_ids], dtype=torch.long, device=device)
        gen = torch.tensor([generated], dtype=torch.long, device=device)

        final, stages = process_logits(x, self.params, prompt, gen, return_stages=True)
        if self.params.is_greedy:
            token = int(final.argmax(dim=-1).item())
        else:
            token = int(sample_from_logits(final, self._get_generator(device)).item())

        if self.record:
            self.trace.append(self._make_step(len(generated), token, final, stages))
        return token

    def _make_step(self, step: int, token: int, final: torch.Tensor, stages: dict) -> StepTrace:
        # "What the model believes": penalties + temperature applied, nothing cut yet.
        before_cut = stages.get("temperature", stages["penalties"])[0]
        probs = torch.softmax(before_cut, dim=-1)
        if self.params.is_greedy:
            final_probs = torch.zeros_like(probs)
            final_probs[token] = 1.0
        else:
            final_probs = torch.softmax(final[0], dim=-1)

        n = min(self.top_n, probs.shape[-1])
        top_ids = torch.topk(probs, n).indices.tolist()
        if token not in top_ids:
            top_ids.append(token)  # always show what was actually chosen

        def cut_by(tid: int) -> str | None:
            for name in FILTER_STAGES:
                if name in stages and not torch.isfinite(stages[name][0, tid]):
                    return name
            return None

        cands = []
        for tid in top_ids:
            rank = int((probs > probs[tid]).sum().item()) + 1
            cb = cut_by(tid)
            cands.append(
                Candidate(
                    token_id=tid, text=self._text(tid), prob=float(probs[tid]),
                    final_prob=float(final_probs[tid]), kept=cb is None,
                    cut_by=cb, chosen=tid == token, rank=rank,
                )
            )
        # Greedy never samples from a set, it just takes the best token.
        n_kept = 1 if self.params.is_greedy else int(torch.isfinite(final[0]).sum().item())
        chosen_rank = next(c.rank for c in cands if c.chosen)
        return StepTrace(
            step=step, chosen_id=token, chosen_text=self._text(token),
            chosen_rank=chosen_rank, candidates=cands, n_kept=n_kept,
        )
