import json

import pytest

from inferscope.cli import main
from inferscope.config import ConfigError, config_from_dict, load_config
from inferscope.metrics.diversity import consistency, distinct_n, mean, repetition_rate
from inferscope.modules.sampling_experiment import best_settings, render_table

# ---------- diversity metrics ----------

def test_distinct_n_counts_unique_over_total():
    assert distinct_n(["a b a b"], 1) == pytest.approx(0.5)  # {a,b} / 4 words
    assert distinct_n(["a b c d"], 1) == 1.0
    assert distinct_n(["a b", "a b"], 2) == pytest.approx(0.5)  # pooled across texts
    assert distinct_n(["a"], 2) is None  # too short for a bigram


def test_repetition_rate_detects_loops():
    assert repetition_rate("a b a b a b", 3) == pytest.approx(0.5)
    assert repetition_rate("one two three four five six", 3) == 0.0


def test_consistency():
    assert consistency(["Paris", "paris.", "Paris", "Lyon"]) == 0.75
    assert consistency(["x", "x", "x"]) == 1.0
    with pytest.raises(ValueError):
        consistency([])


def test_mean_ignores_none():
    assert mean([1.0, None, 3.0]) == 2.0 and mean([None]) is None


# ---------- config ----------

def _cfg(**sampling):
    return {"name": "x", "model": {"name": "m"}, "experiment": "sampling", "sampling": sampling}


def test_sampling_config_parses_settings():
    setting = {"name": "a", "temperature": 0.5, "top_k": 3}
    cfg = config_from_dict(_cfg(repeats=4, settings=[setting]))
    s = cfg.sampling.settings[0]
    assert s.name == "a" and s.params.top_k == 3 and cfg.sampling.repeats == 4


@pytest.mark.parametrize(
    "bad",
    [
        _cfg(settings=[{"name": "a", "top_kk": 3}]),  # typo in a setting
        _cfg(settings=[{"name": "a", "top_p": 2.0}]),  # out of range
        _cfg(settings=[{"name": "a"}, {"name": "a"}]),  # duplicate name
        _cfg(settings=[{"temperature": 1}]),  # no name
        _cfg(settings=[]),  # nothing to run
        _cfg(repeats=1, settings=[{"name": "a"}]),  # cannot measure consistency
        {"name": "x", "model": {"name": "m"}, "experiment": "sampling"},  # no section
        {"name": "x", "model": {"name": "m"}, "experiment": "nope"},
    ],
)
def test_bad_sampling_configs_rejected(bad):
    with pytest.raises(ConfigError):
        config_from_dict(bad)


def test_shipped_sampling_configs_load():
    for p in ["configs/smoke_sampling_tiny.yaml", "configs/sampling_qwen15b.yaml"]:
        cfg = load_config(p)
        assert cfg.experiment == "sampling" and len(cfg.sampling.settings) >= 4


# ---------- reporting rules (synthetic dict = unit-test fixture, not a result) ----------

def _setting(name, acc, cons, d2, rep):
    return {
        "setting": name,
        "factual": {"accuracy_contains": acc, "accuracy_exact": acc, "consistency": cons},
        "creative": {"distinct_2": d2, "repetition_rate": rep, "consistency": 0.1},
    }


def test_best_settings_rules():
    result = {
        "repeats": 10, "seed": 0, "max_repetition_rate": 0.3,
        "settings": [
            _setting("a", 0.8, 0.9, 0.5, 0.1),
            _setting("b", 0.8, 1.0, 0.7, 0.1),   # same accuracy as a, better consistency
            _setting("c", 0.6, 0.5, 0.9, 0.6),   # most diverse but loops -> disqualified
        ],
    }
    assert best_settings(result) == {"factual": "b", "creative": "b"}
    table = render_table(result)
    assert "| a |" in table and "**b**" in table


def test_best_settings_handles_nothing_qualifying():
    result = {
        "repeats": 2, "seed": 0, "max_repetition_rate": 0.1,
        "settings": [_setting("c", 0.6, 0.5, 0.9, 0.6)],
    }
    assert best_settings(result)["creative"] is None


# ---------- end to end (downloads the tiny model) ----------

@pytest.mark.integration
def test_sampling_experiment_end_to_end(tmp_path, capsys):
    assert main(["run", "--config", "configs/smoke_sampling_tiny.yaml",
                 "--results-dir", str(tmp_path)]) == 0
    out = capsys.readouterr().out
    assert "| greedy |" in out and "Best for factual tasks" in out

    row = json.loads(next(tmp_path.glob("*.json")).read_text())
    assert row["experiment"] == "sampling"
    settings = {s["setting"]: s for s in row["metrics"]["sampling"]["settings"]}
    assert set(settings) == {"greedy", "t1.0", "topk5_p0.9_minp0.05", "rep1.3_freq0.5"}
    # Greedy must be perfectly repeatable: this checks determinism, not model quality.
    assert settings["greedy"]["factual"]["consistency"] == 1.0
    assert settings["greedy"]["creative"]["consistency"] == 1.0
    g = settings["greedy"]
    fact_outputs = g["outputs"]["factual"]
    assert len(fact_outputs) == 2 and all(len(v) == 3 for v in fact_outputs.values())

    # `report` reprints the same table from the saved file
    path = next(tmp_path.glob("*.json"))
    assert main(["report", "--result", str(path)]) == 0
    assert "| greedy |" in capsys.readouterr().out
