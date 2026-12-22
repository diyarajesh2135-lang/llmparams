import math

import pytest
import torch
import torch.nn.functional as F

from inferscope.metrics.quality import (
    contains_match,
    exact_match,
    json_matches,
    json_valid,
    normalize,
    perplexity_from_ids,
)


def test_normalize():
    assert normalize("The Nile.") == "nile"
    assert normalize("  Brasília ") == "brasilia"


def test_exact_match():
    assert exact_match("Paris.", ["Paris"])
    assert exact_match("the nile", ["Nile"])
    assert not exact_match("The capital is Paris", ["Paris"])


def test_contains_match_respects_word_boundaries():
    assert contains_match("The capital is Paris.", ["Paris"])
    assert contains_match("It is 12.", ["12"])
    assert not contains_match("It is 12.", ["2"])  # '2' must not match inside '12'
    assert contains_match("Leonardo da Vinci painted it", ["da Vinci"])


def test_json_valid():
    assert json_valid('{"a": 1}')
    assert json_valid('```json\n{"a": 1}\n```')
    assert not json_valid("{a: 1}")
    assert not json_valid("Sure! Here you go")


def test_json_matches_ignores_key_order_but_not_values():
    assert json_matches('{"b": 2, "a": 1}', {"a": 1, "b": 2})
    assert not json_matches('{"a": 1, "b": 3}', {"a": 1, "b": 2})
    assert not json_matches("nope", {"a": 1})


def test_perplexity_equals_manual_cross_entropy(tiny_model):
    ids = torch.tensor([[3, 14, 15, 9, 26, 5, 35, 8]])
    with torch.no_grad():
        logits = tiny_model(input_ids=ids).logits
    # position i predicts token i+1
    manual = F.cross_entropy(logits[0, :-1], ids[0, 1:])
    assert perplexity_from_ids(tiny_model, ids) == pytest.approx(math.exp(manual.item()), rel=1e-5)


def test_perplexity_of_random_model_is_near_vocab_size(tiny_model):
    # An untrained model is ~uniform over the vocab, so perplexity ~ vocab size (100).
    ids = torch.randint(0, 100, (1, 40), generator=torch.Generator().manual_seed(1))
    assert 50 < perplexity_from_ids(tiny_model, ids) < 200


def test_perplexity_needs_two_tokens(tiny_model):
    with pytest.raises(ValueError):
        perplexity_from_ids(tiny_model, torch.tensor([[1]]))
