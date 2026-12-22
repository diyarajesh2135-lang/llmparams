"""Timing data structures and the warmup / repeat / median protocol.

Definitions (used by every module in the project):
- TTFT: time from "start prefill" until the first output token is known.
- TPOT: mean time of each decode step AFTER the first token.
- tokens/sec: generated tokens / total time (prefill + decode). Because prefill is
  included, this is the number a user experiences end to end.
- decode tokens/sec: 1 / TPOT, the steady-state decode speed.
"""

from __future__ import annotations

import statistics
from dataclasses import dataclass, field
from typing import Callable

import torch


def sync(device: str) -> None:
    """Wait for queued GPU work to finish.

    CUDA calls return immediately while the GPU keeps working. Without a synchronize
    before reading the clock, you would time how long it took to *queue* the work, not to
    *do* it. No-op on CPU.
    """
    if device == "cuda":
        torch.cuda.synchronize()


@dataclass
class GenTiming:
    ttft_s: float
    step_times_s: list[float] = field(default_factory=list)  # decode steps after token 1

    @property
    def n_tokens(self) -> int:
        return 1 + len(self.step_times_s)

    @property
    def total_s(self) -> float:
        return self.ttft_s + sum(self.step_times_s)

    @property
    def tpot_s(self) -> float | None:
        """Mean decode-step time; None if only one token was generated."""
        if not self.step_times_s:
            return None
        return sum(self.step_times_s) / len(self.step_times_s)

    @property
    def tokens_per_s(self) -> float:
        return self.n_tokens / self.total_s

    @property
    def decode_tokens_per_s(self) -> float | None:
        tpot = self.tpot_s
        return None if tpot is None else 1.0 / tpot


def _median(values: list[float | None]) -> float | None:
    vals = [v for v in values if v is not None]
    return statistics.median(vals) if vals else None


def summarize(timings: list[GenTiming]) -> dict:
    """Median over repeated runs (robust to one-off stalls), plus the raw values.

    We keep the raw per-repeat values in the result so you can see the spread and nobody
    has to trust the median blindly.
    """
    return {
        "repeats": len(timings),
        "ttft_s": _median([t.ttft_s for t in timings]),
        "tpot_s": _median([t.tpot_s for t in timings]),
        "tokens_per_s": _median([t.tokens_per_s for t in timings]),
        "decode_tokens_per_s": _median([t.decode_tokens_per_s for t in timings]),
        "n_tokens": timings[0].n_tokens,
        "raw": {
            "ttft_s": [t.ttft_s for t in timings],
            "tpot_s": [t.tpot_s for t in timings],
            "tokens_per_s": [t.tokens_per_s for t in timings],
        },
    }


def benchmark(run_once: Callable[[], GenTiming], warmup: int, repeats: int) -> dict:
    """Run `run_once` `warmup` times (discarded), then `repeats` times (measured).

    Warmup matters because the first call pays one-off costs: CUDA context/kernels,
    cuBLAS handle creation, memory allocator growth, lazy imports.
    """
    for _ in range(warmup):
        run_once()
    timings = [run_once() for _ in range(repeats)]
    return summarize(timings)
