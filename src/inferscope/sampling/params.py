"""The knobs that control how the next token is chosen."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class SamplingParams:
    """Decoding settings. Defaults mean 'sample from the plain softmax distribution'.

    temperature        0 = greedy (argmax). <1 sharpens the distribution, >1 flattens it.
    top_k              keep only the k most likely tokens. 0 = off.
    top_p              keep the smallest set of tokens whose probability adds up to p
                       (nucleus sampling). 1.0 = off.
    min_p              drop tokens less likely than min_p x P(most likely token). 0 = off.
    repetition_penalty CTRL-style: >1 makes tokens already in prompt/output less likely.
    frequency_penalty  OpenAI-style: subtract (value x times the token was generated).
    presence_penalty   OpenAI-style: subtract value once if the token was generated at all.
    """

    temperature: float = 1.0
    top_k: int = 0
    top_p: float = 1.0
    min_p: float = 0.0
    repetition_penalty: float = 1.0
    frequency_penalty: float = 0.0
    presence_penalty: float = 0.0

    def __post_init__(self) -> None:
        if self.temperature < 0:
            raise ValueError("temperature must be >= 0 (0 means greedy)")
        if self.top_k < 0:
            raise ValueError("top_k must be >= 0 (0 disables it)")
        if not 0 < self.top_p <= 1:
            raise ValueError("top_p must be in (0, 1]")
        if not 0 <= self.min_p <= 1:
            raise ValueError("min_p must be in [0, 1]")
        if self.repetition_penalty <= 0:
            raise ValueError("repetition_penalty must be > 0")

    @property
    def is_greedy(self) -> bool:
        return self.temperature == 0
