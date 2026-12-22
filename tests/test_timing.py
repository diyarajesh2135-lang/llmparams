import pytest
import torch

from inferscope.generation import decode_ids
from inferscope.metrics.timing import GenTiming, benchmark, summarize


def test_gentiming_derived_values():
    t = GenTiming(ttft_s=1.0, step_times_s=[0.1, 0.3])
    assert t.n_tokens == 3
    assert t.total_s == pytest.approx(1.4)
    assert t.tpot_s == pytest.approx(0.2)
    assert t.tokens_per_s == pytest.approx(3 / 1.4)
    assert t.decode_tokens_per_s == pytest.approx(5.0)


def test_single_token_has_no_tpot():
    t = GenTiming(ttft_s=0.5)
    assert t.tpot_s is None and t.decode_tokens_per_s is None


def test_summarize_uses_median_not_mean():
    # One slow outlier (a stall) must not drag the reported number.
    timings = [GenTiming(1.0, [0.1]), GenTiming(1.1, [0.1]), GenTiming(50.0, [0.1])]
    s = summarize(timings)
    assert s["ttft_s"] == pytest.approx(1.1)
    assert s["raw"]["ttft_s"] == [1.0, 1.1, 50.0]


def test_benchmark_discards_warmup_and_counts_repeats():
    calls = []

    def run_once():
        calls.append(1)
        # first call is "slow" (warmup); later ones are fast
        return GenTiming(ttft_s=10.0 if len(calls) == 1 else 1.0, step_times_s=[0.1])

    s = benchmark(run_once, warmup=1, repeats=3)
    assert len(calls) == 4
    assert s["repeats"] == 3 and s["ttft_s"] == 1.0


def test_decode_ids_uses_injected_clock(tiny_model):
    ticks = iter(range(0, 1000))
    ids = torch.tensor([[1, 2, 3]])
    new_ids, timing = decode_ids(tiny_model, ids, 4, clock=lambda: float(next(ticks)))
    assert len(new_ids) == 4
    assert timing.ttft_s == 1.0 and timing.step_times_s == [1.0, 1.0, 1.0]


def test_decode_ids_matches_hf_generate_greedy(tiny_model):
    """Our cached greedy loop must produce the same tokens as HuggingFace's generate()."""
    ids = torch.tensor([[5, 17, 42, 8]])
    ours, _ = decode_ids(tiny_model, ids, 12)
    ref = tiny_model.generate(ids, max_new_tokens=12, do_sample=False, pad_token_id=0)
    assert ours == ref[0, ids.shape[1]:].tolist()


def test_decode_ids_stops_at_eos(tiny_model):
    ids = torch.tensor([[5, 17, 42, 8]])
    full, _ = decode_ids(tiny_model, ids, 12)
    # Pick a token that first appears at position i > 0, so "stop at its first occurrence"
    # has an unambiguous expected answer.
    i = next((k for k in range(1, len(full)) if full[k] not in full[:k]), None)
    assert i is not None, "random model produced a degenerate constant sequence"
    stopped, _ = decode_ids(tiny_model, ids, 12, eos_id=full[i])
    assert stopped == full[: i + 1]
