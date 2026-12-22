"""The back-of-the-envelope memory formulas, to be compared with measured values.

These are deliberately simple. The interesting part of the project is the GAP between a
formula and a measurement, and explaining it.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch

# Storage cost of one parameter. NF4 is 4 bits = 0.5 byte (ignoring its small per-block
# scaling constants, which is one source of the gap between formula and measurement).
BYTES_PER_PARAM = {"float32": 4.0, "float16": 2.0, "bfloat16": 2.0, "int8": 1.0, "nf4": 0.5}


def bytes_per_param(dtype_name: str, quant: str = "none") -> float:
    """`dtype_name` is the resolved compute/storage dtype, e.g. 'float16'."""
    if quant != "none":
        return BYTES_PER_PARAM[quant]
    return BYTES_PER_PARAM[dtype_name]


def weight_bytes_formula(n_params: int, bytes_per_param_: float) -> float:
    """parameters x bytes per parameter, e.g. 1.5B x 2 bytes ~= 3 GB in FP16."""
    return n_params * bytes_per_param_


@dataclass(frozen=True)
class KVShape:
    layers: int
    kv_heads: int  # key/value heads (fewer than attention heads with GQA)
    head_dim: int


def kv_shape_from_config(config) -> KVShape:
    """Read the KV-cache-relevant dimensions out of a HuggingFace config.

    - GQA models define `num_key_value_heads` < `num_attention_heads`; others share one
      K/V head per attention head (MHA), so we fall back to `num_attention_heads`.
    - `head_dim` is explicit in some configs, otherwise hidden_size / num_attention_heads.
    """
    heads = config.num_attention_heads
    kv_heads = getattr(config, "num_key_value_heads", None) or heads
    head_dim = getattr(config, "head_dim", None) or config.hidden_size // heads
    return KVShape(layers=config.num_hidden_layers, kv_heads=kv_heads, head_dim=head_dim)


def kv_cache_bytes_formula(
    shape: KVShape, seq_len: int, bytes_per_elem: float, batch: int = 1
) -> int:
    """2 x layers x KV heads x head_dim x sequence length x bytes (x batch).

    The leading 2 is one tensor for keys and one for values.
    """
    per_token = 2 * shape.layers * shape.kv_heads * shape.head_dim * bytes_per_elem
    return int(per_token * seq_len * batch)


def count_params_meta(config) -> int:
    """Number of parameters from the config alone, without allocating the weights.

    Building the model on the 'meta' device creates tensors with shapes but no memory, so
    this works instantly, even for a model that would not fit in RAM. It also gives the
    LOGICAL parameter count regardless of how the weights are later quantized.
    """
    from transformers import AutoModelForCausalLM

    with torch.device("meta"):
        model = AutoModelForCausalLM.from_config(config)
    return sum(p.numel() for p in model.parameters())
