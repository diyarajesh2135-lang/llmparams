"""Our samplers vs HuggingFace's implementations on identical random logits."""

import pytest
import torch
from transformers import (
    MinPLogitsWarper,
    RepetitionPenaltyLogitsProcessor,
    TemperatureLogitsWarper,
    TopKLogitsWarper,
    TopPLogitsWarper,
)

from inferscope.sampling import (
    SamplingParams,
    apply_frequency_presence,
    apply_min_p,
    apply_repetition_penalty,
    apply_temperature,
    apply_top_k,
    apply_top_p,
    process_logits,
    sample_from_logits,
)


@pytest.fixture
def logits():
    g = torch.Generator().manual_seed(123)
    return torch.randn(4, 500, generator=g) * 3  # (batch, vocab), fairly spread out


def _ids(batch=4, length=1):
    return torch.zeros(batch, length, dtype=torch.long)  # HF warpers ignore input_ids here


# ---------- vs HuggingFace ----------

@pytest.mark.parametrize("t", [0.3, 0.7, 1.0, 1.5])
def test_temperature_matches_hf(logits, t):
    assert torch.allclose(apply_temperature(logits, t), TemperatureLogitsWarper(t)(_ids(), logits))


@pytest.mark.parametrize("k", [1, 5, 50, 499])
def test_top_k_matches_hf(logits, k):
    assert torch.equal(apply_top_k(logits, k), TopKLogitsWarper(k)(_ids(), logits))


@pytest.mark.parametrize("p", [0.05, 0.3, 0.7, 0.9, 0.99])
def test_top_p_matches_hf(logits, p):
    assert torch.equal(apply_top_p(logits, p), TopPLogitsWarper(p)(_ids(), logits))


@pytest.mark.parametrize("m", [0.01, 0.1, 0.5, 0.9])
def test_min_p_matches_hf(logits, m):
    assert torch.equal(apply_min_p(logits, m), MinPLogitsWarper(m)(_ids(), logits))


@pytest.mark.parametrize("penalty", [1.1, 1.5, 2.0])
def test_repetition_penalty_matches_hf(logits, penalty):
    history = torch.randint(0, 500, (4, 12), generator=torch.Generator().manual_seed(5))
    ours = apply_repetition_penalty(logits, history, penalty)
    ref = RepetitionPenaltyLogitsProcessor(penalty)(history, logits.clone())
    assert torch.allclose(ours, ref)


def test_full_pipeline_matches_chained_hf_warpers(logits):
    """temperature -> top-k -> top-p -> min-p, in the same order HuggingFace uses."""
    params = SamplingParams(temperature=0.8, top_k=50, top_p=0.9, min_p=0.05)
    empty = torch.zeros(4, 0, dtype=torch.long)
    ours = process_logits(logits, params, empty, empty)

    ref = logits.clone()
    for w in [
        TemperatureLogitsWarper(0.8), TopKLogitsWarper(50),
        TopPLogitsWarper(0.9), MinPLogitsWarper(0.05),
    ]:
        ref = w(_ids(), ref)
    assert torch.equal(ours, ref)


# ---------- properties (what the definitions promise) ----------

def test_top_k_keeps_exactly_k_when_no_ties(logits):
    out = apply_top_k(logits, 7)
    assert (torch.isfinite(out).sum(dim=-1) == 7).all()


def test_top_p_keeps_a_minimal_set_reaching_p(logits):
    p = 0.8
    out = apply_top_p(logits, p)
    probs = torch.softmax(logits, -1)
    for row in range(logits.shape[0]):
        kept = torch.isfinite(out[row])
        kept_probs = probs[row][kept].sort(descending=True).values
        assert kept_probs.sum() >= p  # enough mass...
        assert kept_probs[:-1].sum() < p  # ...and dropping the weakest kept token is not enough


def test_top_p_always_keeps_best_token(logits):
    out = apply_top_p(logits, 0.001)
    assert (torch.isfinite(out).sum(dim=-1) == 1).all()
    assert torch.equal(out.argmax(-1), logits.argmax(-1))


def test_top_p_adapts_to_confidence():
    confident = torch.tensor([[10.0, 0.0, 0.0, 0.0, 0.0]])
    unsure = torch.zeros(1, 5)
    assert torch.isfinite(apply_top_p(confident, 0.9)).sum() == 1
    assert torch.isfinite(apply_top_p(unsure, 0.9)).sum() == 5


def test_min_p_threshold_scales_with_top_probability():
    logits = torch.log(torch.tensor([[0.5, 0.3, 0.1, 0.05, 0.05]]))
    out = apply_min_p(logits, 0.25)  # threshold = 0.25 * 0.5 = 0.125 -> keeps 0.5, 0.3
    assert torch.isfinite(out).tolist() == [[True, True, False, False, False]]


def test_disabled_filters_are_noops(logits):
    assert apply_top_k(logits, 0) is logits
    assert apply_top_p(logits, 1.0) is logits
    assert apply_min_p(logits, 0.0) is logits


def test_temperature_extremes():
    logits = torch.tensor([[2.0, 1.0, 0.0]])
    cold = torch.softmax(apply_temperature(logits, 0.05), -1)
    hot = torch.softmax(apply_temperature(logits, 100.0), -1)
    assert cold[0, 0] > 0.999
    assert torch.allclose(hot, torch.full((1, 3), 1 / 3), atol=0.01)


# ---------- penalties (frequency/presence have no HF equivalent: hand-computed) ----------

def test_repetition_penalty_handles_negative_logits():
    logits = torch.tensor([[2.0, -2.0, 1.0]])
    out = apply_repetition_penalty(logits, torch.tensor([[0, 1]]), 2.0)
    # positive logit is divided, negative logit is multiplied: both become less likely
    assert out.tolist() == [[1.0, -4.0, 1.0]]


def test_repetition_penalty_is_per_distinct_token():
    logits = torch.tensor([[2.0, 1.0]])
    once = apply_repetition_penalty(logits, torch.tensor([[0]]), 2.0)
    many = apply_repetition_penalty(logits, torch.tensor([[0, 0, 0]]), 2.0)
    assert torch.equal(once, many)


def test_frequency_and_presence_penalty_hand_computed():
    logits = torch.zeros(1, 5)
    generated = torch.tensor([[1, 1, 3]])  # token 1 twice, token 3 once
    out = apply_frequency_presence(logits, generated, frequency=0.5, presence=1.0)
    # token1: -(0.5*2 + 1.0) = -2.0 ; token3: -(0.5*1 + 1.0) = -1.5 ; others untouched
    assert out.tolist() == [[0.0, -2.0, 0.0, -1.5, 0.0]]


def test_frequency_presence_only_count_generated_tokens_not_prompt():
    params = SamplingParams(temperature=1.0, frequency_penalty=1.0)
    prompt = torch.tensor([[2, 2, 2]])
    generated = torch.zeros(1, 0, dtype=torch.long)
    out = process_logits(torch.zeros(1, 5), params, prompt, generated)
    assert torch.equal(out, torch.zeros(1, 5))


# ---------- sampling ----------

def test_sampling_follows_the_distribution():
    probs = torch.tensor([0.5, 0.3, 0.15, 0.05])
    logits = torch.log(probs).expand(20000, 4).contiguous()
    g = torch.Generator().manual_seed(0)
    draws = sample_from_logits(logits, g)
    freq = torch.bincount(draws, minlength=4).float() / 20000
    assert torch.allclose(freq, probs, atol=0.015)


def test_sampling_never_picks_removed_tokens():
    logits = apply_top_k(torch.randn(5000, 50, generator=torch.Generator().manual_seed(2)), 3)
    allowed = torch.isfinite(logits)
    draws = sample_from_logits(logits, torch.Generator().manual_seed(1))
    assert allowed[torch.arange(5000), draws].all()


# ---------- params validation ----------

@pytest.mark.parametrize(
    "kwargs",
    [{"temperature": -1}, {"top_k": -2}, {"top_p": 0}, {"top_p": 1.5}, {"min_p": 2},
     {"repetition_penalty": 0}],
)
def test_invalid_params_rejected(kwargs):
    with pytest.raises(ValueError):
        SamplingParams(**kwargs)
