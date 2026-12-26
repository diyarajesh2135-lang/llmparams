"""Phase 5 tests: batched generation bookkeeping, streaming decode, vLLM module import."""

import pytest
import torch

from inferscope.config import BatchingCfg, ConfigError, config_from_dict
from inferscope.generation import decode_ids, iter_decode
from inferscope.modules import batching as bt

IDS = torch.tensor([[5, 17, 42, 8, 3]])


def test_iter_decode_matches_decode_ids(tiny_model):
    expected, _ = decode_ids(tiny_model, IDS, 12)
    assert list(iter_decode(tiny_model, IDS, 12)) == expected


def test_iter_decode_stops_at_eos_and_at_the_limit(tiny_model):
    full = list(iter_decode(tiny_model, IDS, 10))
    assert len(full) == 10  # no EOS: runs to the limit
    # EOS is yielded and then decoding stops (the first generated token is the EOS here)
    assert list(iter_decode(tiny_model, IDS, 10, eos_id=full[0])) == [full[0]]
    assert list(iter_decode(tiny_model, IDS, 1)) == full[:1]


def test_build_prompts_is_a_stable_prefix_and_cycles():
    cfg = BatchingCfg()
    p4, p8 = bt.build_prompts(cfg, 4), bt.build_prompts(cfg, 8)
    assert p8[:4] == p4 and len(set(p4)) == 4
    assert len(bt.build_prompts(cfg, 200)) == 200  # more than the eval set: cycles, no crash


def test_cell_arithmetic():
    cell = bt.cell_from_times(
        n=4, max_new=9, prompt_info={"padding_fraction": 0.25},
        ttfts=[0.1, 0.3, 0.2], totals=[1.0, 3.0, 2.0], produced=9, peak=123,
    )
    assert cell["batch_latency_s"] == 2.0 and cell["ttft_s"] == 0.2  # medians
    assert cell["total_tokens"] == 36 and cell["tokens_per_s"] == 18.0
    assert cell["tpot_s"] == pytest.approx((2.0 - 0.2) / 8)
    assert cell["padding_fraction"] == 0.25 and cell["peak_gpu_memory_bytes"] == 123


def _row(engine, rates):
    cells = [{"concurrency": n, "tokens_per_s": r, "batch_latency_s": 1.0, "ttft_s": 0.1}
             for n, r in rates.items() if r is not None]
    cells += [{"concurrency": n, "error": "CUDA out of memory"}
              for n, r in rates.items() if r is None]
    return {"metrics": {"batching": {"engine": engine, "mode": engine + " mode", "cells": cells}}}


def test_render_comparison_shows_ratio_and_errors():
    rows = [_row("hf", {1: 10.0, 4: 30.0, 8: None}), _row("vllm", {1: 12.0, 4: 60.0, 8: 90.0})]
    table = bt.render_comparison(rows)
    assert "2.00x" in table  # 60 / 30 at concurrency 4
    assert "CUDA out of memory" in table  # hf failed at 8: shown, not hidden
    assert "does NOT" not in table and "not continuous" in table.replace("batching's", "")


def test_collect_needs_batching_rows():
    with pytest.raises(ValueError):
        bt.collect([{"metrics": {}}])


def test_config_validation():
    base = {"name": "x", "model": {"name": "m"}, "experiment": "batching"}
    with pytest.raises(ConfigError, match="needs a 'batching' section"):
        config_from_dict(base)
    with pytest.raises(ConfigError, match="engine"):
        config_from_dict({**base, "batching": {"engine": "tgi"}})
    with pytest.raises(ConfigError, match="concurrency"):
        config_from_dict({**base, "batching": {"concurrency": [0]}})
    with pytest.raises(ConfigError, match="gpu_memory_utilization"):
        config_from_dict({**base, "batching": {"gpu_memory_utilization": 1.5}})
    assert config_from_dict({**base, "batching": {}}).batching.engine == "hf"


def test_vllm_module_imports_without_vllm():
    """vLLM is only imported inside the function, so the rest of the project never needs it."""
    import importlib.util

    from inferscope.modules import batching_vllm

    if importlib.util.find_spec("vllm") is None:
        with pytest.raises(ImportError):
            batching_vllm.run_vllm_batching("m", BatchingCfg())


def test_chart_builds():
    pytest.importorskip("plotly")
    from inferscope.analysis.charts import batching_fig

    fig = batching_fig(bt.collect([_row("hf", {1: 10.0, 4: 30.0}), _row("vllm", {1: 12.0})]))
    assert len(fig.data) == 4


@pytest.mark.integration
def test_left_padding_and_batched_equals_single_greedy():
    """Real tokenizer + tiny model: padding is on the left, and batching changes no token."""
    from transformers import AutoModelForCausalLM, AutoTokenizer

    name = "hf-internal-testing/tiny-random-gpt2"
    tok = AutoTokenizer.from_pretrained(name)
    model = AutoModelForCausalLM.from_pretrained(name).eval()
    texts = ["hello", "the quick brown fox jumps over", "a b"]
    batch = bt.tokenize_batch(tok, texts, False, "cpu")
    mask = batch["attention_mask"]
    assert (mask[:, -1] == 1).all()  # every row ends with a real token (padding is on the left)
    assert int(mask[0].sum()) < mask.shape[1]  # the short prompt really was padded
    n, _ = bt.timed_batch_generate(model, tok, batch, 6, "cpu")
    assert n == 6
    out = model.generate(**batch, max_new_tokens=6, min_new_tokens=6, do_sample=False,
                         pad_token_id=tok.pad_token_id)
    for i, text in enumerate(texts):
        single = tok(text, return_tensors="pt")
        alone = model.generate(**single, max_new_tokens=6, min_new_tokens=6, do_sample=False,
                               pad_token_id=tok.pad_token_id)
        assert out[i, mask.shape[1]:].tolist() == alone[0, single["input_ids"].shape[1]:].tolist()
