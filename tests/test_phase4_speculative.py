"""Phase 4 tests: speculative decoding bookkeeping and the greedy-equality guarantee."""

import pytest
import torch
from transformers import GPT2Config, GPT2LMHeadModel

from inferscope.config import ConfigError, SpecCfg, config_from_dict
from inferscope.modules import speculative as sp


def _gpt2(seed: int) -> GPT2LMHeadModel:
    torch.manual_seed(seed)
    cfg = GPT2Config(vocab_size=100, n_positions=128, n_embd=32, n_layer=2, n_head=2,
                     bos_token_id=None, eos_token_id=None)
    return GPT2LMHeadModel(cfg).eval()


@pytest.fixture(scope="module")
def target():
    return _gpt2(0)


IDS = torch.tensor([[5, 17, 42, 8, 3]])


def test_self_draft_accepts_everything(target):
    """A draft identical to the target is always right: every round yields k + 1 tokens."""
    draft = _gpt2(0)
    sp.configure_draft(draft, 3)
    with sp.record_rounds() as rounds:
        spec_ids, _ = sp.timed_generate(target, IDS, 12, "cpu", draft)
    base_ids, _ = sp.timed_generate(target, IDS, 12, "cpu")
    assert spec_ids == base_ids
    stats = sp.summarize_rounds(rounds)
    assert stats["acceptance_rate"] == 1.0
    assert all(d <= 3 for d, _ in rounds)  # never drafts more than k
    assert stats["tokens_per_target_pass"] >= 3  # (full rounds give 4; the last may be cut short)


def test_bad_draft_still_gives_identical_greedy_output(target):
    """The core guarantee: a wrong draft costs speed, never correctness."""
    draft = _gpt2(123)  # different random weights => mostly wrong guesses
    sp.configure_draft(draft, 4)
    with sp.record_rounds() as rounds:
        spec_ids, _ = sp.timed_generate(target, IDS, 20, "cpu", draft)
    base_ids, _ = sp.timed_generate(target, IDS, 20, "cpu")
    assert spec_ids == base_ids
    assert sp.summarize_rounds(rounds)["acceptance_rate"] < 1.0


def test_record_rounds_restores_the_original_method():
    from transformers.generation.candidate_generator import AssistedCandidateGenerator

    before = AssistedCandidateGenerator.update_candidate_strategy
    with sp.record_rounds():
        assert AssistedCandidateGenerator.update_candidate_strategy is not before
    assert AssistedCandidateGenerator.update_candidate_strategy is before


def test_configure_draft_pins_k_and_disables_adaptation():
    draft = _gpt2(1)
    sp.configure_draft(draft, 6)
    gc = draft.generation_config
    assert gc.num_assistant_tokens == 6
    assert gc.num_assistant_tokens_schedule == "constant"
    assert gc.assistant_confidence_threshold == 0.0


def test_summarize_and_aggregate_arithmetic():
    assert sp.summarize_rounds([(4, 4), (4, 1), (4, 0)]) == {
        "rounds": 3, "drafted": 12, "accepted": 5,
        "acceptance_rate": 5 / 12, "tokens_per_target_pass": (5 + 3) / 3,
    }
    assert sp.summarize_rounds([])["acceptance_rate"] is None
    items = [
        {"baseline_s": 2.0, "spec_s": 1.0, "new_tokens": 10, "drafted": 8, "accepted": 6,
         "rounds": 2, "identical": True},
        {"baseline_s": 2.0, "spec_s": 4.0, "new_tokens": 10, "drafted": 8, "accepted": 2,
         "rounds": 2, "identical": False},
    ]
    agg = sp.aggregate(items)
    assert agg["speedup"] == pytest.approx(4.0 / 5.0)
    assert agg["acceptance_rate"] == pytest.approx(8 / 16)
    assert agg["identical_fraction"] == 0.5
    assert agg["tokens_per_target_pass"] == pytest.approx((8 + 4) / 4)


def test_build_prompts_takes_first_n_per_category():
    cfg = SpecCfg(prompts_per_type=2, use_chat_template=False)
    prompts = sp.build_prompts(cfg)
    assert set(prompts) == {"factual", "extraction", "open"}
    assert all(len(v) == 2 for v in prompts.values())
    assert prompts["factual"][0].startswith("Question:")


def test_config_validation():
    base = {"name": "x", "model": {"name": "m"}, "experiment": "speculative"}
    with pytest.raises(ConfigError, match="needs a 'speculative' section"):
        config_from_dict(base)
    with pytest.raises(ConfigError, match="num_draft_tokens"):
        config_from_dict({**base, "speculative": {"num_draft_tokens": [0]}})
    with pytest.raises(ConfigError, match="Unknown key"):
        config_from_dict({**base, "speculative": {"typo": 1}})
    cfg = config_from_dict({**base, "speculative": {"num_draft_tokens": [3]}})
    assert cfg.speculative.num_draft_tokens == [3]


def test_render_table_and_chart():
    cell = {"prompt_type": "factual", "k": 4, "speedup": 1.5, "acceptance_rate": 0.8,
            "tokens_per_target_pass": 3.2, "baseline_tokens_per_s": 10.0,
            "spec_tokens_per_s": 15.0, "identical_fraction": 1.0, "n_prompts": 3}
    result = {"draft_model": "d", "max_new_tokens": 32, "cells": [cell, {**cell, "k": 8}]}
    table = sp.render_table(result)
    assert "1.50x" in table and "80.0%" in table
    pytest.importorskip("plotly")
    from inferscope.analysis.charts import speculative_fig

    assert len(speculative_fig(result).data) == 2
