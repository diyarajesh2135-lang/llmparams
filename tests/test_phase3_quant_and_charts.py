"""Quantization report, knee finder, charts and config. Rows here are synthetic test
fixtures to exercise the logic; they are NOT measurements."""

import copy
import glob

import pytest
import torch

from inferscope.analysis.knee import find_knee
from inferscope.config import ConfigError, ModelCfg, config_from_dict, load_config
from inferscope.loaders import bnb_config, bnb_kwargs, load_model
from inferscope.modules.quantization import collect_points, findings, render_table

GIB = 2**30


# ---------- knee ----------

def test_knee_picks_point_that_beats_linear_tradeoff():
    # (memory, perplexity): the middle point saves a lot of memory for little quality loss
    points = [(3.0, 10.0), (1.6, 10.2), (1.0, 14.0)]
    assert find_knee(points) == 1


def test_no_knee_when_tradeoff_is_linear_or_worse():
    assert find_knee([(3.0, 10.0), (2.0, 12.0), (1.0, 14.0)]) is None  # exactly linear
    assert find_knee([(3.0, 10.0), (2.0, 13.5), (1.0, 14.0)]) is None  # worse than linear


def test_knee_degenerate_inputs():
    assert find_knee([(1.0, 1.0), (2.0, 2.0)]) is None  # too few points
    assert find_knee([(1.0, 5.0), (2.0, 5.0), (3.0, 5.0)]) is None  # no quality change
    assert find_knee([(1.0, 1.0), (1.0, 2.0), (1.0, 3.0)]) is None  # no memory change


def test_knee_is_order_independent():
    pts = [(1.0, 14.0), (3.0, 10.0), (1.6, 10.2)]
    assert pts[find_knee(pts)] == (1.6, 10.2)


# ---------- quantization report ----------

def _row(name, quant, dtype, peak, weights, formula, ppl, acc, tps):
    return {
        "name": name, "experiment": "baseline", "device": "cuda",
        "env": {"gpu_name": "TEST-GPU"},
        "metrics": {
            "dtype": dtype, "quant": quant, "peak_gpu_memory_bytes": peak,
            "weights_bytes": weights, "weights_bytes_formula": formula, "perplexity": ppl,
            "ttft_s": 0.1, "tokens_per_s": tps,
            "quality": {"factual_contains_match": acc, "n_factual": 50, "json_valid_rate": 1.0},
        },
    }


@pytest.fixture
def rows():
    return [
        _row("q_nf4", "nf4", "float16", 1.0 * GIB, 0.9 * GIB, 0.7 * GIB, 14.0, 0.60, 40.0),
        _row("q_fp16", "none", "float16", 3.4 * GIB, 3.0 * GIB, 3.0 * GIB, 10.0, 0.80, 50.0),
        _row("q_int8", "int8", "float16", 1.9 * GIB, 1.7 * GIB, 1.5 * GIB, 10.2, 0.78, 20.0),
    ]


def test_collect_points_sorts_by_memory_and_finds_reference_and_knee(rows):
    res = collect_points(rows)
    assert [p["label"] for p in res["points"]] == ["float16", "int8", "nf4"]
    assert res["reference"] == "float16" and res["knee"] == "int8"
    assert res["memory_kind"] == "peak GPU memory"


def test_collect_points_falls_back_to_weights_when_peak_missing(rows):
    rows[0]["metrics"]["peak_gpu_memory_bytes"] = None  # e.g. one run happened on CPU
    res = collect_points(rows)
    assert "weights" in res["memory_kind"]
    assert res["points"][0]["memory_bytes"] == res["points"][0]["weights_bytes"]


def test_findings_are_plain_sentences_computed_from_rows(rows):
    sentences = findings(collect_points(rows))
    nf4 = next(s for s in sentences if s.startswith("nf4"))
    assert "-70.6%" in nf4  # 1.0 / 3.4 GiB
    assert "-20.0 points" in nf4  # 0.80 -> 0.60
    assert "+40.0%" in nf4  # perplexity 10 -> 14
    assert "-20.0%" in nf4  # tokens/sec 50 -> 40


def test_render_table_marks_knee(rows):
    table = render_table(collect_points(rows))
    assert "| int8 |" in table and "<- knee" in table
    assert "measured/formula" in table


def test_collect_points_rejects_bad_input(rows):
    with pytest.raises(ValueError):
        collect_points(rows[:1])
    bad = copy.deepcopy(rows)
    bad[0]["experiment"] = "kv_cache"
    with pytest.raises(ValueError):
        collect_points(bad)


# ---------- charts ----------

def _kv_result():
    row = lambda n, m: {  # noqa: E731
        "context_length": n, "cache_seq_len": n + 15, "kv_cache_bytes_measured": m,
        "kv_cache_bytes_formula": m, "kv_cache_bytes_formula_if_mha": 6 * m,
    }
    return {
        "model_shape": {"layers": 4, "kv_heads": 2, "attention_heads": 12, "head_dim": 8,
                        "dtype": "torch.float16"},
        "context_scaling": [row(512, 1000), row(1024, 2000), {"context_length": 8192, "oom": True}],
        "cache_on_off": {
            "prompt_tokens": 8,
            "with_cache": {"step_times_s": [0.01, 0.01, 0.01]},
            "without_cache": {"step_times_s": [0.01, 0.02, 0.03]},
        },
    }


def test_charts_build_and_save(tmp_path, rows):
    pytest.importorskip("plotly")
    from inferscope.analysis import charts

    res = collect_points(rows)
    fig = charts.quality_vs_memory_fig(res)
    assert len(fig.data) == 2  # all configs + the knee marker
    kv = _kv_result()
    mem = charts.kv_memory_fig(kv)
    assert len(mem.data) == 3 and len(mem.data[1].x) == 2  # oom row is not plotted
    assert len(charts.cache_latency_fig(kv["cache_on_off"]).data) == 2
    paths = charts.save_figure(fig, tmp_path / "sub" / "chart")
    assert paths[0].suffix == ".html" and "<html" in paths[0].read_text(encoding="utf-8")


def test_kv_memory_chart_omits_gqa_line_for_mha_models():
    pytest.importorskip("plotly")
    from inferscope.analysis import charts

    kv = _kv_result()
    kv["model_shape"]["kv_heads"] = kv["model_shape"]["attention_heads"]
    assert len(charts.kv_memory_fig(kv).data) == 2


# ---------- bitsandbytes config + loader guards + config validation ----------

def test_bnb_settings():
    assert bnb_kwargs("int8", torch.float16) == {"load_in_8bit": True}
    nf4 = bnb_kwargs("nf4", torch.float16)
    assert nf4["load_in_4bit"] and nf4["bnb_4bit_quant_type"] == "nf4"
    assert nf4["bnb_4bit_compute_dtype"] == torch.float16
    assert nf4["bnb_4bit_use_double_quant"] is False
    with pytest.raises(ValueError):
        bnb_kwargs("int3", torch.float16)


def test_bnb_config_object_matches_settings():
    pytest.importorskip("bitsandbytes")  # only installed on GPU machines (extra: gpu)
    assert bnb_config("int8", torch.float16).load_in_8bit
    c4 = bnb_config("nf4", torch.float16)
    assert c4.load_in_4bit and c4.bnb_4bit_quant_type == "nf4"


def test_quantized_load_without_gpu_fails_before_downloading():
    if torch.cuda.is_available():
        pytest.skip("GPU present")
    with pytest.raises(RuntimeError, match="CUDA"):
        load_model(ModelCfg(name="this/does-not-exist", quant="nf4"))


@pytest.mark.parametrize(
    "model",
    [{"name": "m", "quant": "int4"}, {"name": "m", "quant": "nf4", "device": "cpu"}],
)
def test_bad_quant_configs_rejected(model):
    with pytest.raises(ConfigError):
        config_from_dict({"name": "x", "model": model})


@pytest.mark.parametrize(
    "kv",
    [{"context_lengths": []}, {"context_lengths": [0, 512]}, {"decode_tokens": 1},
     {"nocache_new_tokens": 3}, {"unknown": 1}],
)
def test_bad_kv_configs_rejected(kv):
    with pytest.raises(ConfigError):
        config_from_dict({"name": "x", "model": {"name": "m"}, "experiment": "kv_cache",
                          "kv_cache": kv})


def test_kv_experiment_requires_section():
    with pytest.raises(ConfigError):
        config_from_dict({"name": "x", "model": {"name": "m"}, "experiment": "kv_cache"})


def test_every_shipped_config_loads():
    paths = sorted(glob.glob("configs/*.yaml"))
    assert len(paths) >= 10
    for p in paths:
        assert load_config(p).name


def test_quant_configs_differ_only_in_quant():
    cfgs = {q: load_config(f"configs/quant_{q}_qwen15b.yaml") for q in ("fp16", "int8", "nf4")}
    assert [c.model.quant for c in cfgs.values()] == ["none", "int8", "nf4"]
    for c in cfgs.values():
        assert c.model.dtype == "float16" and c.model.device == "cuda"
    base = cfgs["fp16"]
    for c in cfgs.values():
        assert c.bench == base.bench and c.eval == base.eval and c.model.name == base.model.name
