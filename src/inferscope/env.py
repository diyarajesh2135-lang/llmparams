"""Record the environment so every result is reproducible.

A tokens/sec number is meaningless without knowing the GPU, driver and library versions.
"""

from __future__ import annotations

import platform
import subprocess
import sys
from datetime import datetime, timezone


def _run(cmd: list[str]) -> str | None:
    """Run a command, return stripped stdout or None if unavailable."""
    try:
        out = subprocess.run(cmd, capture_output=True, text=True, timeout=10, check=True)
        return out.stdout.strip() or None
    except (OSError, subprocess.SubprocessError):
        return None


def utc_timestamp() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def collect_env() -> dict:
    import torch
    import transformers

    cuda = torch.cuda.is_available()
    env = {
        "python": sys.version.split()[0],
        "os": platform.platform(),
        "cpu": platform.processor() or None,
        "torch": torch.__version__,
        "transformers": transformers.__version__,
        "cuda_available": cuda,
        "cuda_version": torch.version.cuda,
        # None (not "") on CPU, so a missing GPU can never be mistaken for a real name.
        "gpu_name": torch.cuda.get_device_name(0) if cuda else None,
        "gpu_total_memory_bytes": (
            torch.cuda.get_device_properties(0).total_memory if cuda else None
        ),
        "gpu_compute_capability": list(torch.cuda.get_device_capability(0)) if cuda else None,
        # torch does not expose the driver version; nvidia-smi does (None if not installed).
        "nvidia_driver": _run(["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"])
        if cuda
        else None,
        "git_sha": _run(["git", "rev-parse", "--short", "HEAD"]),
    }
    return env
