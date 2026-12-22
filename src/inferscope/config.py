"""YAML config -> typed dataclasses.

WHY dataclasses + strict parsing: a typo like `warmpu: 2` in a YAML file would otherwise be
silently ignored and you'd benchmark with the default. We reject unknown keys instead, so
the config that is saved in the results row is exactly what ran.
"""

from __future__ import annotations

import dataclasses
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Optional

import yaml

VALID_DTYPES = {"auto", "float16", "float32", "bfloat16"}


class ConfigError(ValueError):
    """Raised when a config file is malformed."""


@dataclass
class ModelCfg:
    name: str  # HuggingFace repo id or local path
    dtype: str = "auto"  # auto = float16 on GPU, float32 on CPU
    device: str = "auto"  # auto | cpu | cuda


@dataclass
class BenchCfg:
    """Speed benchmark settings."""

    prompt: str = "The key idea behind caching key and value tensors in a transformer is"
    max_new_tokens: int = 32
    warmup: int = 1  # runs we throw away (CUDA kernels compile/cache on first use)
    repeats: int = 5  # measured runs; we report the median


@dataclass
class EvalCfg:
    """Quality evaluation settings (the fixed eval set from Module 6)."""

    enabled: bool = True
    path: str = "data/eval_set.jsonl"
    limit_per_category: Optional[int] = None  # None = use every item
    max_new_tokens: int = 48
    use_chat_template: bool = False  # True for *-Instruct models
    perplexity_path: str = "data/perplexity_sample.txt"
    perplexity_max_tokens: int = 256


@dataclass
class RunCfg:
    name: str
    model: ModelCfg
    bench: BenchCfg = field(default_factory=BenchCfg)
    eval: EvalCfg = field(default_factory=EvalCfg)


def _build(cls: type, data: dict[str, Any], where: str):
    """Construct dataclass `cls` from dict, rejecting unknown keys."""
    if not isinstance(data, dict):
        raise ConfigError(f"'{where}' must be a mapping, got {type(data).__name__}")
    allowed = {f.name for f in dataclasses.fields(cls)}
    unknown = set(data) - allowed
    if unknown:
        raise ConfigError(
            f"Unknown key(s) in '{where}': {sorted(unknown)}. Allowed: {sorted(allowed)}"
        )
    return cls(**data)


def config_from_dict(d: dict[str, Any]) -> RunCfg:
    if not isinstance(d, dict):
        raise ConfigError("Config root must be a mapping")
    allowed = {"name", "model", "bench", "eval"}
    unknown = set(d) - allowed
    if unknown:
        raise ConfigError(
            f"Unknown top-level key(s): {sorted(unknown)}. Allowed: {sorted(allowed)}"
        )
    for required in ("name", "model"):
        if required not in d:
            raise ConfigError(f"Missing required key '{required}'")

    cfg = RunCfg(
        name=str(d["name"]),
        model=_build(ModelCfg, d["model"], "model"),
        bench=_build(BenchCfg, d.get("bench", {}), "bench"),
        eval=_build(EvalCfg, d.get("eval", {}), "eval"),
    )
    _validate(cfg)
    return cfg


def _validate(cfg: RunCfg) -> None:
    if cfg.model.dtype not in VALID_DTYPES:
        raise ConfigError(f"model.dtype must be one of {sorted(VALID_DTYPES)}")
    if cfg.model.device not in {"auto", "cpu", "cuda"}:
        raise ConfigError("model.device must be auto, cpu or cuda")
    if cfg.bench.repeats < 1 or cfg.bench.warmup < 0:
        raise ConfigError("bench.repeats must be >= 1 and bench.warmup >= 0")
    if cfg.bench.max_new_tokens < 1 or cfg.eval.max_new_tokens < 1:
        raise ConfigError("max_new_tokens must be >= 1")


def load_config(path: str | Path) -> RunCfg:
    with open(path, encoding="utf-8") as f:
        raw = yaml.safe_load(f)
    return config_from_dict(raw)
