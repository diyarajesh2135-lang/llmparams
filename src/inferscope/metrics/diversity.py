"""Metrics for comparing several sampled outputs: consistency, diversity, repetition.

Texts are split into lowercase words, so punctuation/case don't count as differences.
Unlike `quality.normalize`, we KEEP articles ("a", "the"): they are real words, and
dropping them would distort n-gram statistics of ordinary prose.
"""

from __future__ import annotations

import re
from collections import Counter

from inferscope.metrics.quality import normalize


def words(text: str) -> list[str]:
    return re.findall(r"\w+", text.lower())


def ngrams(tokens: list[str], n: int) -> list[tuple[str, ...]]:
    return [tuple(tokens[i : i + n]) for i in range(len(tokens) - n + 1)]


def distinct_n(texts: list[str], n: int) -> float | None:
    """Unique n-grams / total n-grams, pooled over all `texts`. Range (0, 1].

    1.0 = no n-gram ever repeats (very varied). Low = the same phrases keep coming back.
    None if the texts are too short to contain any n-gram.
    """
    grams: list[tuple[str, ...]] = []
    for t in texts:
        grams.extend(ngrams(words(t), n))
    if not grams:
        return None
    return len(set(grams)) / len(grams)


def repetition_rate(text: str, n: int = 3) -> float | None:
    """Fraction of n-gram occurrences inside ONE text that repeat an earlier n-gram.

    0.0 = nothing repeats; near 1.0 = the model is looping. This is 1 - distinct-n of a
    single output.
    """
    d = distinct_n([text], n)
    return None if d is None else 1.0 - d


def consistency(outputs: list[str]) -> float:
    """Share of outputs equal to the most common output (after normalisation).

    10 samples, 8 identical -> 0.8. Greedy decoding should give 1.0.
    """
    if not outputs:
        raise ValueError("need at least one output")
    counts = Counter(normalize(o) for o in outputs)
    return counts.most_common(1)[0][1] / len(outputs)


def mean(values: list[float | None]) -> float | None:
    vals = [v for v in values if v is not None]
    return sum(vals) / len(vals) if vals else None
