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

from inferscope.sampling.params import SamplingParams

VALID_DTYPES = {"auto", "float16", "float32", "bfloat16"}


class ConfigError(ValueError):
    """Raised when a config file is malformed."""


@dataclass
class ModelCfg:
    name: str  # HuggingFace repo id or local path
    dtype: str = "auto"  # auto = float16 on GPU, float32 on CPU
    device: str = "auto"  # auto | cpu | cuda
    # Weight quantization with bitsandbytes (needs a CUDA GPU): none | int8 | nf4.
    # (A GPTQ/AWQ checkpoint is selected by its repo name with quant: none.)
    quant: str = "none"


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
class NamedSetting:
    name: str
    params: SamplingParams


@dataclass
class SamplingExpCfg:
    """Module 1 experiment: run the same prompts `repeats` times under each setting."""

    settings: list[NamedSetting] = field(default_factory=list)
    repeats: int = 10
    seed: int = 0  # sample r of prompt i uses seed + 1000*i + r, so runs are reproducible
    factual_limit: Optional[int] = None  # None = all 50 factual prompts
    creative_limit: Optional[int] = None  # None = all 10 open prompts
    max_new_tokens_factual: int = 16
    max_new_tokens_creative: int = 64
    # "Best creative setting" must not loop: repetition rate above this disqualifies it.
    max_repetition_rate: float = 0.3


@dataclass
class KvCacheCfg:
    """Module 3 experiment: KV cache memory vs context length, and cache on vs off."""

    context_lengths: list[int] = field(default_factory=lambda: [512, 1024, 2048, 4096])
    decode_tokens: int = 16  # tokens generated at each context length (1 prefill + steps)
    warmup: int = 1
    repeats: int = 3
    nocache_prompt_tokens: int = 32
    nocache_new_tokens: int = 128
    nocache_repeats: int = 3


@dataclass
class SpecCfg:
    """Module 4 experiment: speculative decoding (small draft model + big target model)."""

    draft_model: str = "Qwen/Qwen2.5-0.5B-Instruct"
    draft_dtype: str = "auto"
    num_draft_tokens: list[int] = field(default_factory=lambda: [2, 4, 8])  # k, tried one by one
    prompts_per_type: int = 5  # prompts taken from each eval-set category (the "prompt types")
    max_new_tokens: int = 64
    warmup: int = 1  # untimed generations before measuring (CUDA warm-up)
    repeats: int = 2  # each prompt is timed this many times per mode; the median is used
    use_chat_template: bool = True  # True for *-Instruct models
    eval_path: str = "data/eval_set.jsonl"


@dataclass
class BatchingCfg:
    """Module 5 experiment: N concurrent requests served as one batch (HF static or vLLM)."""

    engine: str = "hf"  # hf (static batching via generate) | vllm (continuous batching)
    concurrency: list[int] = field(default_factory=lambda: [1, 4, 8, 16])
    max_new_tokens: int = 64  # EVERY request generates exactly this many tokens (EOS ignored)
    warmup: int = 1
    repeats: int = 3
    use_chat_template: bool = True
    eval_path: str = "data/eval_set.jsonl"
    # vLLM only: share of GPU memory it may reserve up front, and its max context length.
    gpu_memory_utilization: float = 0.85
    max_model_len: int = 1024


@dataclass
class RunCfg:
    name: str
    model: ModelCfg
    bench: BenchCfg = field(default_factory=BenchCfg)
    eval: EvalCfg = field(default_factory=EvalCfg)
    experiment: str = "baseline"  # baseline | sampling | kv_cache
    sampling: Optional[SamplingExpCfg] = None
    kv_cache: Optional[KvCacheCfg] = None
    speculative: Optional[SpecCfg] = None
    batching: Optional[BatchingCfg] = None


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
    allowed = {"name", "model", "bench", "eval", "experiment", "sampling", "kv_cache",
               "speculative", "batching"}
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
        experiment=str(d.get("experiment", "baseline")),
        sampling=_build_sampling(d["sampling"]) if "sampling" in d else None,
        kv_cache=_build(KvCacheCfg, d["kv_cache"], "kv_cache") if "kv_cache" in d else None,
        speculative=(
            _build(SpecCfg, d["speculative"], "speculative") if "speculative" in d else None
        ),
        batching=_build(BatchingCfg, d["batching"], "batching") if "batching" in d else None,
    )
    _validate(cfg)
    return cfg


def _build_sampling(d: dict[str, Any]) -> SamplingExpCfg:
    if not isinstance(d, dict):
        raise ConfigError("'sampling' must be a mapping")
    d = dict(d)
    raw_settings = d.pop("settings", [])
    cfg = _build(SamplingExpCfg, d, "sampling")
    names = set()
    for i, s in enumerate(raw_settings):
        if not isinstance(s, dict) or "name" not in s:
            raise ConfigError(f"sampling.settings[{i}] must be a mapping with a 'name'")
        s = dict(s)
        name = str(s.pop("name"))
        if name in names:
            raise ConfigError(f"Duplicate sampling setting name '{name}'")
        names.add(name)
        try:
            params = _build(SamplingParams, s, f"sampling.settings[{name}]")
        except ValueError as e:  # SamplingParams range checks
            if isinstance(e, ConfigError):
                raise
            raise ConfigError(f"sampling.settings[{name}]: {e}") from e
        cfg.settings.append(NamedSetting(name=name, params=params))
    return cfg


def _validate(cfg: RunCfg) -> None:
    if cfg.model.dtype not in VALID_DTYPES:
        raise ConfigError(f"model.dtype must be one of {sorted(VALID_DTYPES)}")
    if cfg.model.device not in {"auto", "cpu", "cuda"}:
        raise ConfigError("model.device must be auto, cpu or cuda")
    if cfg.model.quant not in {"none", "int8", "nf4"}:
        raise ConfigError("model.quant must be none, int8 or nf4")
    if cfg.model.quant != "none" and cfg.model.device == "cpu":
        raise ConfigError("bitsandbytes quantization (int8/nf4) needs a CUDA GPU, not cpu")
    if cfg.bench.repeats < 1 or cfg.bench.warmup < 0:
        raise ConfigError("bench.repeats must be >= 1 and bench.warmup >= 0")
    if cfg.bench.max_new_tokens < 1 or cfg.eval.max_new_tokens < 1:
        raise ConfigError("max_new_tokens must be >= 1")
    if cfg.experiment not in {"baseline", "sampling", "kv_cache", "speculative", "batching"}:
        raise ConfigError(
            "experiment must be 'baseline', 'sampling', 'kv_cache', 'speculative' or 'batching'"
        )
    if cfg.experiment == "batching":
        b = cfg.batching
        if b is None:
            raise ConfigError("experiment 'batching' needs a 'batching' section")
        if b.engine not in {"hf", "vllm"}:
            raise ConfigError("batching.engine must be 'hf' or 'vllm'")
        if not b.concurrency or any(n < 1 for n in b.concurrency):
            raise ConfigError("batching.concurrency must be positive integers")
        if b.max_new_tokens < 2 or b.repeats < 1 or b.warmup < 0:
            raise ConfigError("batching: max_new_tokens >= 2, repeats >= 1, warmup >= 0")
        if not 0.1 <= b.gpu_memory_utilization <= 0.99:
            raise ConfigError("batching.gpu_memory_utilization must be between 0.1 and 0.99")
    if cfg.experiment == "speculative":
        sp = cfg.speculative
        if sp is None:
            raise ConfigError("experiment 'speculative' needs a 'speculative' section")
        if sp.draft_dtype not in VALID_DTYPES:
            raise ConfigError(f"speculative.draft_dtype must be one of {sorted(VALID_DTYPES)}")
        if not sp.num_draft_tokens or any(k < 1 for k in sp.num_draft_tokens):
            raise ConfigError("speculative.num_draft_tokens must be positive integers")
        if sp.prompts_per_type < 1 or sp.repeats < 1 or sp.warmup < 0 or sp.max_new_tokens < 2:
            raise ConfigError(
                "speculative: prompts_per_type >= 1, repeats >= 1, warmup >= 0, max_new_tokens >= 2"
            )
    if cfg.experiment == "kv_cache":
        kv = cfg.kv_cache
        if kv is None:
            raise ConfigError("experiment 'kv_cache' needs a 'kv_cache' section")
        if not kv.context_lengths or any(n < 1 for n in kv.context_lengths):
            raise ConfigError("kv_cache.context_lengths must be positive integers")
        if kv.decode_tokens < 2 or kv.repeats < 1 or kv.nocache_repeats < 1 or kv.warmup < 0:
            raise ConfigError("kv_cache: decode_tokens >= 2, repeats >= 1, warmup >= 0")
        if kv.nocache_new_tokens < 10 or kv.nocache_prompt_tokens < 1:
            raise ConfigError("kv_cache: nocache_new_tokens >= 10 and nocache_prompt_tokens >= 1")
    if cfg.experiment == "sampling":
        if cfg.sampling is None or not cfg.sampling.settings:
            raise ConfigError("experiment 'sampling' needs a 'sampling' section with settings")
        if cfg.sampling.repeats < 2:
            raise ConfigError("sampling.repeats must be >= 2 to measure consistency")


def load_config(path: str | Path) -> RunCfg:
    with open(path, encoding="utf-8") as f:
        raw = yaml.safe_load(f)
    return config_from_dict(raw)
