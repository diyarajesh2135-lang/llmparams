"""Phase 5 tests for the HTTP server (fake engine, so no model is needed)."""

import json
import threading

import pytest

pytest.importorskip("fastapi")
pytest.importorskip("prometheus_client")
from fastapi.testclient import TestClient  # noqa: E402

from inferscope.serving.app import create_app  # noqa: E402


class FakeEngine:
    model_name, device = "fake-model", "cpu"

    def __init__(self, fail=False):
        self.fail = fail

    def stream(self, prompt, max_new_tokens):
        for i in range(max_new_tokens):
            if self.fail and i == 1:
                raise RuntimeError("boom")
            yield f"t{i} ", i
        yield "END", None  # held-back text flushed at the end: must NOT count as a token


def _client(**kw):
    return TestClient(create_app(FakeEngine(**kw.pop("engine", {})), **kw))


def _lines(client) -> list[str]:
    return client.get("/metrics").text.splitlines()


def test_health():
    r = _client().get("/health")
    assert r.status_code == 200
    assert r.json() == {"status": "ok", "model": "fake-model", "device": "cpu"}


def test_generate_json():
    r = _client().post("/generate", json={"prompt": "hi", "max_new_tokens": 3})
    body = r.json()
    assert r.status_code == 200
    assert body["text"] == "t0 t1 t2 END"
    assert body["new_tokens"] == 3  # the flushed 'END' is text, not a token
    assert body["ttft_s"] >= 0 and body["latency_s"] >= body["ttft_s"]


def test_streaming_sse_events():
    with _client().stream("POST", "/generate",
                          json={"prompt": "hi", "max_new_tokens": 2, "stream": True}) as r:
        assert r.headers["content-type"].startswith("text/event-stream")
        events = [json.loads(line[len("data: "):]) for line in r.iter_lines()
                  if line.startswith("data: ")]
    assert [e.get("text") for e in events[:-1]] == ["t0 ", "t1 ", "END"]
    assert events[-1]["done"] is True and events[-1]["new_tokens"] == 2


@pytest.mark.parametrize("payload", [
    {"prompt": ""}, {"prompt": "hi", "max_new_tokens": 0},
    {"prompt": "hi", "max_new_tokens": 9999}, {"max_new_tokens": 5}, {"prompt": "x" * 5000},
])
def test_invalid_requests_are_rejected(payload):
    assert _client(max_new_tokens_limit=16).post("/generate", json=payload).status_code == 422


def test_metrics_count_requests_and_tokens():
    c = _client()
    c.post("/generate", json={"prompt": "a", "max_new_tokens": 3})
    c.post("/generate", json={"prompt": "b", "max_new_tokens": 2})
    lines = _lines(c)
    assert 'inferscope_requests_total{status="ok"} 2.0' in lines
    assert "inferscope_generated_tokens_total 5.0" in lines
    assert "inferscope_requests_in_flight 0.0" in lines
    assert "inferscope_ttft_seconds_count 2.0" in lines
    assert any('model="fake-model"' in ln for ln in lines if ln.startswith("inferscope_model_info"))


def test_engine_failure_is_a_500_and_counted():
    c = _client(engine={"fail": True})
    r = c.post("/generate", json={"prompt": "a", "max_new_tokens": 4})
    assert r.status_code == 500 and "boom" in r.json()["detail"]
    lines = _lines(c)
    assert 'inferscope_requests_total{status="error"} 1.0' in lines
    assert "inferscope_requests_in_flight 0.0" in lines


def test_each_app_has_its_own_metrics():
    a, b = _client(), _client()
    a.post("/generate", json={"prompt": "a", "max_new_tokens": 1})
    assert not any(ln.startswith("inferscope_requests_total{") for ln in _lines(b))


@pytest.mark.integration
def test_hf_engine_streams_the_same_text_as_decoding_all_tokens():
    from transformers import AutoModelForCausalLM, AutoTokenizer

    from inferscope.serving.engine import HFEngine

    name = "hf-internal-testing/tiny-random-gpt2"
    tok = AutoTokenizer.from_pretrained(name)
    model = AutoModelForCausalLM.from_pretrained(name).eval()
    engine = HFEngine(model, tok, "cpu", name)
    events = list(engine.stream("The quick brown fox", 12))
    token_ids = [t for _, t in events if t is not None]
    assert len(token_ids) == 12
    assert "".join(text for text, _ in events) == tok.decode(token_ids, skip_special_tokens=True)

    # several threads at once: the lock serialises them, every answer is the same
    results = []
    def work():
        results.append("".join(t for t, _ in engine.stream("The quick brown fox", 12)))
    threads = [threading.Thread(target=work) for _ in range(4)]
    [t.start() for t in threads]
    [t.join() for t in threads]
    assert len(set(results)) == 1 and len(results) == 4
