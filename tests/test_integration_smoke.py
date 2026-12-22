"""End to end: the smoke config must produce a complete results row.

Downloads hf-internal-testing/tiny-random-gpt2 (under 1 MB) from the HuggingFace Hub on first run.
Deselect with: pytest -m "not integration"
"""

import json

import pytest

from inferscope.cli import main

pytestmark = pytest.mark.integration


def test_smoke_config_writes_complete_row(tmp_path):
    assert main(["run", "--config", "configs/smoke_tiny.yaml", "--results-dir", str(tmp_path)]) == 0

    files = list(tmp_path.glob("*.json"))
    assert len(files) == 1
    row = json.loads(files[0].read_text())

    for key in ["config", "env", "metrics", "timestamp", "device", "name"]:
        assert key in row
    m = row["metrics"]
    assert m["ttft_s"] > 0 and m["tpot_s"] > 0 and m["tokens_per_s"] > 0
    assert m["repeats"] == 3 and m["n_tokens"] == 16
    assert m["weights_bytes"] > 0
    assert "peak_gpu_memory_bytes" in m
    assert m["perplexity"] > 0
    q = m["quality"]
    assert q["n_factual"] == 3 and q["n_extraction"] == 3
    for k in ["factual_exact_match", "json_valid_rate"]:
        assert 0.0 <= q[k] <= 1.0
    assert row["config"]["model"]["name"] == "hf-internal-testing/tiny-random-gpt2"

