"""Load a HuggingFace causal LM: plain FP16/FP32, or bitsandbytes INT8 / NF4 (CUDA only).

GPTQ/AWQ pre-quantized checkpoints load through the same call when you give their repo
name (transformers reads the checkpoint's own quantization config), provided the extra
packages are installed; that path is untested in this project. GGUF/llama.cpp is not
implemented.
"""

from __future__ import annotations

import importlib.util

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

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


def bnb_kwargs(quant: str, compute_dtype: torch.dtype) -> dict:
    """The bitsandbytes settings for each quantization level, as plain keyword arguments.

    Kept separate from `bnb_config` because building a BitsAndBytesConfig needs the
    bitsandbytes package installed, which is only true on a GPU machine; these settings
    can be unit-tested anywhere.

    int8: LLM.int8() - weights stored as 8-bit integers; outlier feature columns are kept in
          fp16 (that mixed-precision trick is what keeps quality, and also costs speed).
    nf4 : 4-bit NormalFloat from QLoRA. The 16 levels are placed at quantiles of a normal
          distribution, because trained weights are roughly normally distributed around 0.
          Weights are dequantized to `compute_dtype` for each matmul. Double quantization
          (which also quantizes the scale constants) is left off to keep the setup simple.
    """
    if quant == "int8":
        return {"load_in_8bit": True}
    if quant == "nf4":
        return {
            "load_in_4bit": True,
            "bnb_4bit_quant_type": "nf4",
            "bnb_4bit_compute_dtype": compute_dtype,
            "bnb_4bit_use_double_quant": False,
        }
    raise ValueError(f"unknown quant level {quant!r}")


def bnb_config(quant: str, compute_dtype: torch.dtype) -> BitsAndBytesConfig:
    return BitsAndBytesConfig(**bnb_kwargs(quant, compute_dtype))


def load_model(cfg: ModelCfg):
    """Return (model, tokenizer, device). Model is in eval mode on `device`."""
    device = resolve_device(cfg.device)
    dtype = resolve_dtype(cfg.dtype, device)
    if cfg.quant != "none":
        # Check preconditions BEFORE downloading anything.
        if device != "cuda":
            raise RuntimeError(
                f"quant={cfg.quant!r} needs a CUDA GPU (bitsandbytes). Run it on Colab/Kaggle."
            )
        if importlib.util.find_spec("bitsandbytes") is None:
            raise RuntimeError("bitsandbytes is not installed: pip install -e '.[gpu]'")

    tokenizer = AutoTokenizer.from_pretrained(cfg.name)
    if tokenizer.pad_token is None:
        # GPT-2 style tokenizers have no pad token; we only need one for batching later.
        tokenizer.pad_token = tokenizer.eos_token

    # transformers 4.55.3 takes `torch_dtype` (verified in its source; renamed to `dtype`
    # in later releases, so revisit this line if you upgrade).
    if cfg.quant != "none":
        # Quantized weights are placed on the GPU while loading; calling .to() afterwards
        # is not allowed for bitsandbytes models.
        model = AutoModelForCausalLM.from_pretrained(
            cfg.name,
            torch_dtype=dtype,
            quantization_config=bnb_config(cfg.quant, dtype),
            device_map={"": 0},
        )
    else:
        model = AutoModelForCausalLM.from_pretrained(cfg.name, torch_dtype=dtype)
        model.to(device)
    model.eval()  # disables dropout; we only do inference
    return model, tokenizer, device
