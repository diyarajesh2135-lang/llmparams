"""End to end KV cache lab on the tiny model (downloads <1 MB on first run)."""

import json

import pytest

from inferscope.cli import main

pytestmark = pytest.mark.integration


def test_kv_cache_experiment_end_to_end(tmp_path, capsys):
    assert main(["run", "--config", "configs/smoke_kv_tiny.yaml",
                 "--results-dir", str(tmp_path)]) == 0
    out = capsys.readouterr().out
    assert "| context |" in out and "Greedy outputs identical" in out

    path = next(tmp_path.glob("*.json"))
    row = json.loads(path.read_text())
    kv = row["metrics"]["kv_cache"]
    assert [r["context_length"] for r in kv["context_scaling"]] == [16, 64, 128]
    for r in kv["context_scaling"]:
        # measured cache size must equal the formula exactly (same dtype, same shape)
        assert r["measured_over_formula"] == 1.0
        assert r["cache_seq_len"] == r["context_length"] + 3  # decode_tokens=4 -> 3 fed back
        assert r["ttft_s"] > 0 and r["tpot_s"] > 0
        assert r["peak_gpu_memory_bytes"] is None  # CPU run: never a fake number
    oo = kv["cache_on_off"]
    assert len(oo["with_cache"]["step_times_s"]) == 29 == len(oo["without_cache"]["step_times_s"])
    assert isinstance(oo["outputs_identical"], bool)
    m = row["metrics"]
    assert m["quant"] == "none" and m["n_params"] > 0 and m["weights_bytes_formula"] > 0

    assert main(["report", "--result", str(path)]) == 0
    assert "| context |" in capsys.readouterr().out


def test_plot_kv_cache_writes_charts(tmp_path):
    pytest.importorskip("plotly")
    assert main(["run", "--config", "configs/smoke_kv_tiny.yaml",
                 "--results-dir", str(tmp_path)]) == 0
    path = next(tmp_path.glob("*.json"))
    assert main(["plot", "kv-cache", "--results", str(path), "--out", str(tmp_path / "c")]) == 0
    assert (tmp_path / "c" / "kv_memory_vs_context.html").exists()
    assert (tmp_path / "c" / "decode_latency_cache_on_off.html").exists()
