"""Quality metrics: exact match, JSON validity, perplexity."""

from __future__ import annotations

import json
import math
import re
import string
import unicodedata

import torch

# ---------- text matching ----------

def normalize(text: str) -> str:
    """Lowercase, strip accents/punctuation/articles/extra spaces (SQuAD-style).

    So "The Nile." and "nile" compare equal, and "Brasília" equals "Brasilia".
    """
    text = unicodedata.normalize("NFKD", text)
    text = "".join(c for c in text if not unicodedata.combining(c))
    text = text.lower()
    text = "".join(c for c in text if c not in string.punctuation)
    text = re.sub(r"\b(a|an|the)\b", " ", text)
    return " ".join(text.split())


def exact_match(prediction: str, answers: list[str]) -> bool:
    """True if the whole (normalized) prediction equals any accepted answer."""
    pred = normalize(prediction)
    return any(pred == normalize(a) for a in answers)


def contains_match(prediction: str, answers: list[str]) -> bool:
    """Lenient: an accepted answer appears as whole words inside the prediction.

    Small models are often verbose ("The capital is Paris."), which exact match punishes.
    We match on word boundaries so the answer "2" does not match inside "12".
    """
    pred_tokens = normalize(prediction).split()
    for a in answers:
        ans_tokens = normalize(a).split()
        n = len(ans_tokens)
        if n == 0:
            continue
        for i in range(len(pred_tokens) - n + 1):
            if pred_tokens[i : i + n] == ans_tokens:
                return True
    return False


# ---------- JSON ----------

_FENCE = re.compile(r"^```(?:json)?\s*(.*?)\s*```$", re.DOTALL)


def parse_json(text: str):
    """Parse model output as JSON; return (ok, value). Tolerates ```json fences."""
    t = text.strip()
    m = _FENCE.match(t)
    if m:
        t = m.group(1)
    try:
        return True, json.loads(t)
    except (json.JSONDecodeError, ValueError):
        return False, None


def json_valid(text: str) -> bool:
    return parse_json(text)[0]


def json_matches(text: str, expected: dict) -> bool:
    """Valid JSON AND equal to the expected object (key order is irrelevant)."""
    ok, value = parse_json(text)
    return ok and value == expected


# ---------- perplexity ----------

@torch.inference_mode()
def perplexity_from_ids(model, input_ids: torch.Tensor) -> float:
    """exp(mean negative log-likelihood of each token given the tokens before it).

    Lower is better: it is how 'surprised' the model is by real text. Passing
    labels=input_ids makes HF shift them internally so position i predicts token i+1,
    and average the cross-entropy over the (seq_len - 1) predicted tokens.
    """
    if input_ids.shape[1] < 2:
        raise ValueError("Need at least 2 tokens to compute perplexity")
    loss = model(input_ids=input_ids, labels=input_ids).loss
    return math.exp(loss.float().item())


def perplexity(model, tokenizer, text: str, device: str, max_tokens: int = 256) -> float:
    ids = tokenizer(text, return_tensors="pt").input_ids[:, :max_tokens].to(device)
    return perplexity_from_ids(model, ids)
