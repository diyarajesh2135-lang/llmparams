import pytest
import torch

from inferscope.generation import decode_ids
from inferscope.sampling import Candidate, Sampler, SamplingParams, StepTrace
from inferscope.sampling.viewer import render_html, render_text

PROMPT = [5, 17, 42, 8]


def _ids():
    return torch.tensor([PROMPT])


def test_greedy_sampler_equals_argmax_decode_and_hf_generate(tiny_model):
    default, _ = decode_ids(tiny_model, _ids(), 10)
    sampler = Sampler(SamplingParams(temperature=0), PROMPT)
    ours, _ = decode_ids(tiny_model, _ids(), 10, choose=sampler)
    ref = tiny_model.generate(_ids(), max_new_tokens=10, do_sample=False, pad_token_id=0)
    assert ours == default == ref[0, len(PROMPT):].tolist()


def test_top_k_1_is_greedy_at_any_temperature(tiny_model):
    greedy, _ = decode_ids(tiny_model, _ids(), 10)
    s = Sampler(SamplingParams(temperature=2.0, top_k=1), PROMPT, seed=3)
    out, _ = decode_ids(tiny_model, _ids(), 10, choose=s)
    assert out == greedy


def test_same_seed_is_reproducible_different_seed_differs(tiny_model):
    p = SamplingParams(temperature=1.5)

    def run(seed):
        out, _ = decode_ids(tiny_model, _ids(), 20, choose=Sampler(p, PROMPT, seed=seed))
        return out

    assert run(1) == run(1)
    assert len({tuple(run(s)) for s in range(5)}) > 1  # a random-weights model is ~uniform


def test_trace_records_every_step_and_marks_chosen_once(tiny_model):
    s = Sampler(SamplingParams(temperature=1.0, top_k=3), PROMPT, seed=0, record=True)
    out, _ = decode_ids(tiny_model, _ids(), 6, choose=s)
    assert len(s.trace) == len(out) == 6
    for step, st in enumerate(s.trace):
        assert st.step == step and st.chosen_id == out[step]
        assert sum(c.chosen for c in st.candidates) == 1
        assert st.n_kept == 3


def test_trace_flags_which_filter_cut_each_token(tiny_model):
    s = Sampler(SamplingParams(temperature=1.0, top_k=3), PROMPT, seed=0, record=True)
    decode_ids(tiny_model, _ids(), 4, choose=s)
    for st in s.trace:
        top10 = [c for c in st.candidates if c.rank <= 10]
        for c in top10:
            if c.rank <= 3:
                assert c.kept and c.cut_by is None
            else:
                assert not c.kept and c.cut_by == "top_k"
                assert c.final_prob == 0
        # sampled-from probabilities of the survivors sum to 1
        assert sum(c.final_prob for c in st.candidates) == pytest.approx(1.0, abs=1e-5)


def test_trace_top_p_cut_is_reported_as_top_p(tiny_model):
    s = Sampler(SamplingParams(temperature=1.0, top_p=0.05), PROMPT, seed=0, record=True)
    decode_ids(tiny_model, _ids(), 3, choose=s)
    cut = [c for st in s.trace for c in st.candidates if not c.kept]
    assert cut and all(c.cut_by == "top_p" for c in cut)


def test_trace_candidates_are_ranked_and_probs_descend(tiny_model):
    s = Sampler(SamplingParams(), PROMPT, seed=0, record=True, top_n=10)
    decode_ids(tiny_model, _ids(), 3, choose=s)
    for st in s.trace:
        top = [c for c in st.candidates if c.rank <= 10]
        probs = [c.prob for c in sorted(top, key=lambda c: c.rank)]
        assert probs == sorted(probs, reverse=True)


def test_greedy_trace_marks_one_survivor(tiny_model):
    s = Sampler(SamplingParams(temperature=0), PROMPT, record=True)
    decode_ids(tiny_model, _ids(), 3, choose=s)
    for st in s.trace:
        assert st.n_kept == 1 and st.chosen_rank == 1


# ---------- viewer rendering (hand-built trace; values are test fixtures only) ----------

def _fake_trace():
    cands = [
        Candidate(1, "A", 0.6, 0.75, True, None, True, 1),
        Candidate(2, "<script>", 0.2, 0.25, True, None, False, 2),
        Candidate(3, "z", 0.1, 0.0, False, "top_k", False, 3),
    ]
    return [StepTrace(0, 1, "A", 1, cands, n_kept=2)]


def test_render_text_shows_cuts_and_chosen():
    txt = render_text(_fake_trace(), SamplingParams(top_k=2))
    assert "CUT by top_k" in txt and "<- chosen" in txt and "top_k=2" in txt


def test_render_html_escapes_token_text_and_is_standalone():
    page = render_html(_fake_trace(), SamplingParams(top_k=2), prompt="hi <b>")
    assert "<script>" not in page.replace("&lt;script&gt;", "")
    assert "&lt;script&gt;" in page and "cut by top_k" in page
    assert "http://" not in page and "https://" not in page  # no external resources
