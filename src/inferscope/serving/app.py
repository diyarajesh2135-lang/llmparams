"""FastAPI app: POST /generate (JSON or streamed), GET /health, GET /metrics.

`create_app(engine)` takes any object with `.stream(prompt, max_new_tokens)`, `.model_name` and
`.device`, so tests can use a fake engine and need no model.
"""

import json
import time
from typing import Iterator

from fastapi import FastAPI, HTTPException
from fastapi.responses import Response, StreamingResponse
from prometheus_client import CONTENT_TYPE_LATEST, generate_latest
from pydantic import BaseModel, Field

from inferscope.serving.metrics import ServerMetrics


def create_app(engine, max_new_tokens_limit: int = 256, max_prompt_chars: int = 4000) -> FastAPI:
    app = FastAPI(title="InferScope server")
    metrics = ServerMetrics(engine.model_name, engine.device)

    class GenerateRequest(BaseModel):
        prompt: str = Field(min_length=1, max_length=max_prompt_chars)
        max_new_tokens: int = Field(default=64, ge=1, le=max_new_tokens_limit)
        stream: bool = False

    @app.get("/health")
    def health():
        return {"status": "ok", "model": engine.model_name, "device": engine.device}

    @app.get("/metrics")
    def prometheus_metrics():
        return Response(generate_latest(metrics.registry), media_type=CONTENT_TYPE_LATEST)

    def run(req: GenerateRequest) -> Iterator[tuple[str, dict | None]]:
        """Drive the engine, recording metrics. Yields (text, None) then ('', summary)."""
        start = time.perf_counter()
        n_tokens, ttft, status = 0, None, "error"
        metrics.in_flight.inc()
        try:
            for text, _token in engine.stream(req.prompt, req.max_new_tokens):
                if _token is not None:  # None marks held-back text flushed at the end
                    if ttft is None:
                        ttft = time.perf_counter() - start
                        metrics.ttft.observe(ttft)
                    n_tokens += 1
                    metrics.tokens.inc()
                if text:
                    yield text, None
            status = "ok"
            yield "", {"new_tokens": n_tokens, "ttft_s": ttft,
                       "latency_s": time.perf_counter() - start}
        except GeneratorExit:  # the client disconnected mid-stream
            status = "cancelled"
            raise
        finally:
            metrics.in_flight.dec()
            metrics.requests.labels(status=status).inc()
            metrics.latency.observe(time.perf_counter() - start)

    @app.post("/generate")
    def generate(req: GenerateRequest):
        if req.stream:
            def events() -> Iterator[str]:
                for text, summary in run(req):
                    payload = {"text": text} if summary is None else {"done": True, **summary}
                    yield f"data: {json.dumps(payload)}\n\n"  # Server-Sent Events framing

            return StreamingResponse(events(), media_type="text/event-stream")
        pieces, summary = [], {}
        try:
            for text, s in run(req):
                if s is None:
                    pieces.append(text)
                else:
                    summary = s
        except Exception as e:  # noqa: BLE001 - report model failures as a clean 500
            raise HTTPException(status_code=500, detail=f"generation failed: {e}") from e
        return {"text": "".join(pieces), **summary}

    return app
