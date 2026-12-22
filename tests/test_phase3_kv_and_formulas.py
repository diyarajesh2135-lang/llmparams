from types import SimpleNamespace

import pytest
import torch
from transformers import DynamicCache

from inferscope.analysis.formulas import (
    KVShape,
    bytes_per_param,
    count_params_meta,
    kv_cache_bytes_formula,
    kv_shape_from_config,
    weight_bytes_formula,
)
from inferscope.generation import _forward_kwargs, decode_ids
from inferscope.metrics.memory import kv_cache_bytes

PROMPT = torch.tensor([[5, 17, 42, 8, 3, 9, 11, 2, 7, 30, 31, 32]])


# ---------- formulas ----------

def test_kv_formula_known_value():
    # Qwen2.5-1.5B shape (28 layers, 2 KV heads, head_dim 128) at 4096 tokens in fp16:
    # 2 * 28 * 2 * 128 * 4096 * 2 bytes = 117,440,512 bytes = exactly 112 MiB.
    shape = KVShape(layers=28, kv_heads=2, head_dim=128)
    assert kv_cache_bytes_formula(shape, 4096, 2) == 117_440_512
    assert kv_cache_bytes_formula(shape, 4096, 2) == 112 * 2**20


def test_kv_formula_scales_linearly_with_seq_and_batch():
    shape = KVShape(4, 2, 8)
    base = kv_cache_bytes_formula(shape, 100, 2)
    assert kv_cache_bytes_formula(shape, 200, 2) == 2 * base
    assert kv_cache_bytes_formula(shape, 100, 2, batch=3) == 3 * base


def test_kv_shape_from_config_handles_gqa_mha_and_explicit_head_dim():
    gqa = SimpleNamespace(num_hidden_layers=28, num_attention_heads=12, num_key_value_heads=2,
                          hidden_size=1536)
    assert kv_shape_from_config(gqa) == KVShape(28, 2, 128)
    mha = SimpleNamespace(num_hidden_layers=4, num_attention_heads=8, hidden_size=64)
    assert kv_shape_from_config(mha) == KVShape(4, 8, 8)  # no kv-head field -> MHA
    explicit = SimpleNamespace(num_hidden_layers=2, num_attention_heads=4, num_key_value_heads=4,
                               hidden_size=64, head_dim=32)
    assert kv_shape_from_config(explicit).head_dim == 32


def test_gqa_shrinks_cache_by_head_ratio():
    gqa, mha = KVShape(28, 2, 128), KVShape(28, 12, 128)
    assert kv_cache_bytes_formula(mha, 1000, 2) == 6 * kv_cache_bytes_formula(gqa, 1000, 2)


def test_weight_formula():
    # 1.5B parameters x 2 bytes = 3.0 GB (the example from the project spec)
    assert weight_bytes_formula(1_500_000_000, bytes_per_param("float16")) == 3_000_000_000
    assert bytes_per_param("float16", "nf4") == 0.5
    assert bytes_per_param("float16", "int8") == 1.0
    assert bytes_per_param("float32") == 4.0


def test_count_params_meta_matches_real_model(tiny_model):
    assert count_params_meta(tiny_model.config) == sum(p.numel() for p in tiny_model.parameters())


# ---------- measured KV cache == formula (exact, on CPU) ----------

@pytest.mark.parametrize("n_new", [2, 6])
def test_measured_cache_equals_formula_exactly(tiny_model, n_new):
    cache = DynamicCache()
    decode_ids(tiny_model, PROMPT, n_new, cache=cache)
    seq = cache.get_seq_length()
    # the last generated token is never fed back, so the cache holds prompt + n_new - 1
    assert seq == PROMPT.shape[1] + n_new - 1
    shape = kv_shape_from_config(tiny_model.config)
    elem = torch.empty((), dtype=tiny_model.dtype).element_size()
    formula = kv_cache_bytes_formula(shape, seq, elem)
    assert kv_cache_bytes(cache) == formula


# ---------- cache on / off ----------

def test_no_cache_decoding_gives_same_tokens_as_cached(tiny_model):
    cached, t1 = decode_ids(tiny_model, PROMPT, 12, use_cache=True)
    uncached, t2 = decode_ids(tiny_model, PROMPT, 12, use_cache=False)
    assert cached == uncached
    assert len(t1.step_times_s) == len(t2.step_times_s) == 11


def test_no_cache_run_leaves_no_cache(tiny_model):
    cache = DynamicCache()
    decode_ids(tiny_model, PROMPT, 4, use_cache=False, cache=cache)
    assert cache.get_seq_length() == 0  # nothing was stored


def test_forward_kwargs_requests_last_logits_only(tiny_model):
    assert _forward_kwargs(tiny_model) == {"logits_to_keep": 1}
    out = tiny_model(input_ids=PROMPT, logits_to_keep=1)
    assert out.logits.shape == (1, 1, tiny_model.config.vocab_size)
    full = tiny_model(input_ids=PROMPT).logits[:, -1, :]
    assert torch.allclose(out.logits[:, -1, :], full, atol=1e-6)
