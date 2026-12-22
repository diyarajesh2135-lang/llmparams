import pytest
import torch
from transformers import GPT2Config, GPT2LMHeadModel


@pytest.fixture(scope="session")
def tiny_model():
    """A small randomly-initialised GPT-2. No download, so unit tests run offline.

    eos_token_id=None so the model never 'stops early' by chance; that keeps
    comparisons against model.generate() deterministic.
    """
    torch.manual_seed(0)
    cfg = GPT2Config(
        vocab_size=100, n_positions=64, n_embd=32, n_layer=2, n_head=2,
        bos_token_id=None, eos_token_id=None,
    )
    return GPT2LMHeadModel(cfg).eval()
