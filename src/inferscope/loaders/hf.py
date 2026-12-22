"""Load a HuggingFace causal LM in plain FP16/FP32.

Quantized loaders (INT8, NF4, GPTQ, GGUF) are added in Phase 3 next to this file.
"""

from __future__ import annotations

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from inferscope.config import ModelCfg


def resolve_device(pref: str) -> str:
    if pref == "cuda" and not torch.cuda.is_available():
        # Fail loudly: silently falling back to CPU would produce a "GPU" result that isn't.
        raise RuntimeError("model.device is 'cuda' but no CUDA GPU is available")
    if pref == "auto":
        return "cuda" if torch.cuda.is_available() else "cpu"
    return pref


def resolve_dtype(pref: str, device: str) -> torch.dtype:
    """Pick the torch dtype.

    - auto: FP16 on GPU (fast, halves memory), FP32 on CPU (FP16 matmuls on CPU are
      slow or unsupported for many ops).
    - bfloat16 needs compute capability >= 8.0 (Ampere+). The T4 is 7.5, where BF16 is
      only emulated and slow, so we refuse rather than benchmark something misleading.
      (torch.cuda.is_bf16_supported() can return True for emulation, so we check the
      capability directly.)
    """
    if pref == "auto":
        return torch.float16 if device == "cuda" else torch.float32
    if pref == "bfloat16" and device == "cuda":
        major, _ = torch.cuda.get_device_capability(0)
        if major < 8:
            raise RuntimeError(
                "bfloat16 is not natively supported on this GPU (compute capability < 8.0, "
                "e.g. T4). Use dtype: float16."
            )
    return {"float16": torch.float16, "float32": torch.float32, "bfloat16": torch.bfloat16}[pref]


def param_bytes(model: torch.nn.Module) -> int:
    """Bytes taken by the weights: sum(numel * bytes-per-element).

    This is the 'parameters x bytes per parameter' formula from the spec, measured on the
    real loaded model. It works on CPU too.
    """
    return sum(p.numel() * p.element_size() for p in model.parameters())


def load_model(cfg: ModelCfg):
    """Return (model, tokenizer, device). Model is in eval mode on `device`."""
    device = resolve_device(cfg.device)
    dtype = resolve_dtype(cfg.dtype, device)

    tokenizer = AutoTokenizer.from_pretrained(cfg.name)
    if tokenizer.pad_token is None:
        # GPT-2 style tokenizers have no pad token; we only need one for batching later.
        tokenizer.pad_token = tokenizer.eos_token

    # transformers 4.55.3 takes `torch_dtype` (verified in its source; renamed to `dtype`
    # in later releases, so revisit this line if you upgrade).
    model = AutoModelForCausalLM.from_pretrained(cfg.name, torch_dtype=dtype)
    model.to(device)
    model.eval()  # disables dropout; we only do inference
    return model, tokenizer, device
