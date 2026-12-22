import pytest
import yaml

from inferscope.config import ConfigError, config_from_dict, load_config


def test_minimal_config_uses_defaults():
    cfg = config_from_dict({"name": "x", "model": {"name": "m"}})
    assert cfg.model.dtype == "auto"
    assert cfg.bench.repeats == 5 and cfg.bench.warmup == 1


def test_unknown_key_rejected_with_helpful_message():
    with pytest.raises(ConfigError, match="warmpu"):
        config_from_dict({"name": "x", "model": {"name": "m"}, "bench": {"warmpu": 2}})


def test_unknown_top_level_key_rejected():
    with pytest.raises(ConfigError):
        config_from_dict({"name": "x", "model": {"name": "m"}, "oops": 1})


def test_missing_model_rejected():
    with pytest.raises(ConfigError, match="model"):
        config_from_dict({"name": "x"})


@pytest.mark.parametrize(
    "patch",
    [
        {"model": {"name": "m", "dtype": "int3"}},
        {"bench": {"repeats": 0}},
        {"model": {"name": "m", "device": "tpu"}},
    ],
)
def test_invalid_values_rejected(patch):
    d = {"name": "x", "model": {"name": "m"}, **patch}
    with pytest.raises(ConfigError):
        config_from_dict(d)


def test_shipped_configs_load():
    for p in ["configs/smoke_tiny.yaml", "configs/baseline_qwen05b.yaml"]:
        assert load_config(p).name


def test_load_from_yaml_file(tmp_path):
    p = tmp_path / "c.yaml"
    p.write_text(yaml.safe_dump({"name": "n", "model": {"name": "m"}}))
    assert load_config(p).name == "n"
