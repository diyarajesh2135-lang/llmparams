"""Peak GPU memory measurement."""

from __future__ import annotations

from contextlib import contextmanager

import torch


class PeakMemory:
    """Holds the result of a `track_peak_memory()` block."""

    def __init__(self) -> None:
        self.peak_bytes: int | None = None  # None on CPU: we never report a fake 0


@contextmanager
def track_peak_memory(device: str):
    """Measure peak GPU memory allocated inside the `with` block.

    `reset_peak_memory_stats` sets the peak to the *current* allocation, so weights that
    are already on the GPU are included in the peak (what you need to fit on a 16 GB T4).
    max_memory_allocated counts tensors only; nvidia-smi shows more because it also counts
    the CUDA context and the allocator's cached-but-free blocks.
    """
    result = PeakMemory()
    if device != "cuda":
        yield result
        return
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    try:
        yield result
    finally:
        torch.cuda.synchronize()
        result.peak_bytes = int(torch.cuda.max_memory_allocated())
