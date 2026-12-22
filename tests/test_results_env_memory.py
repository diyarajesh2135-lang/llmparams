import json

import pytest
import torch

from inferscope.env import collect_env, utc_timestamp
from inferscope.evaluate import format_prompt, load_eval_set
from inferscope.loaders import param_bytes, resolve_device, resolve_dtype
from inferscope.metrics.memory import track_peak_memory
from inferscope.results import flatten, load_results, write_result


def test_write_result_roundtrip_and_no_tmp_left(tmp_path):
    row = {"name": "my run/1", "timestamp": utc_timestamp(), "metrics": {"a": {"b": 1}}}
    path = write_result(row, tmp_path)
    assert path.exists() and not list(tmp_path.glob("*.tmp"))
    assert "/" not in path.name.replace(".json", "")
    loaded = json.loads(path.read_text())
    assert loaded["metrics"]["a"]["b"] == 1 and loaded["schema_version"] == 1
    assert load_results(tmp_path)[0]["name"] == "my run/1"


def test_write_result_never_overwrites(tmp_path):
    row = {"name": "same", "timestamp": "2026-12-22T10:00:00Z", "metrics": {"v": 1}}
    p1 = write_result(row, tmp_path)
    p2 = write_result({**row, "metrics": {"v": 2}}, tmp_path)
    assert p1 != p2
    assert json.loads(p1.read_text())["metrics"]["v"] == 1
    assert json.loads(p2.read_text())["metrics"]["v"] == 2


def test_flatten():
    assert flatten({"a": {"b": 1, "c": {"d": 2}}, "e": [1]}) == {"a.b": 1, "a.c.d": 2, "e": [1]}


def test_collect_env_has_required_fields():
    env = collect_env()
    for key in ["python", "torch", "transformers", "cuda_available", "gpu_name", "nvidia_driver"]:
        assert key in env
    if not env["cuda_available"]:
        assert env["gpu_name"] is None  # never a fake name on CPU


def test_memory_is_none_on_cpu():
    with track_peak_memory("cpu") as m:
        pass
    assert m.peak_bytes is None


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")
def test_memory_measures_allocation_on_gpu():
    with track_peak_memory("cuda") as m:
        x = torch.empty(1024, 1024, 64, device="cuda")  # 256 MiB of fp32
        del x
    assert m.peak_bytes >= 256 * 2**20


def test_param_bytes_matches_formula(tiny_model):
    n = sum(p.numel() for p in tiny_model.parameters())
    assert param_bytes(tiny_model) == n * 4  # fp32 = 4 bytes/param


def test_dtype_resolution():
    assert resolve_dtype("auto", "cpu") == torch.float32
    assert resolve_dtype("auto", "cuda") == torch.float16
    assert resolve_dtype("float16", "cpu") == torch.float16


def test_explicit_cuda_without_gpu_fails_loudly():
    if torch.cuda.is_available():
        pytest.skip("GPU present")
    with pytest.raises(RuntimeError, match="cuda"):
        resolve_device("cuda")


def test_eval_set_has_expected_sizes_and_unique_ids():
    items = load_eval_set("data/eval_set.jsonl")
    counts = {}
    for it in items:
        counts[it["category"]] = counts.get(it["category"], 0) + 1
    assert counts == {"factual": 50, "extraction": 20, "open": 10}
    assert len({it["id"] for it in items}) == len(items)
    for it in items:
        if it["category"] == "factual":
            assert it["answers"]
        if it["category"] == "extraction":
            assert set(it["keys"]) == set(it["expected"])


def test_format_prompt_differs_by_chat_template():
    item = {"category": "factual", "prompt": "Q?", "answers": ["a"]}
    assert format_prompt(item, False).endswith("Answer:")
    assert not format_prompt(item, True).endswith("Answer:")
