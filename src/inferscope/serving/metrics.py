"""Prometheus metrics. A fresh registry per app (not the global one) so tests don't collide."""

from __future__ import annotations

from prometheus_client import CollectorRegistry, Counter, Gauge, Histogram

LATENCY_BUCKETS = (0.05, 0.1, 0.25, 0.5, 1, 2, 5, 10, 30, 60)


class ServerMetrics:
    def __init__(self, model_name: str, device: str):
        self.registry = CollectorRegistry()
        self.requests = Counter(
            "inferscope_requests_total", "Generation requests by outcome.", ["status"],
            registry=self.registry,
        )
        self.tokens = Counter(
            "inferscope_generated_tokens_total", "Tokens generated.", registry=self.registry
        )
        self.in_flight = Gauge(
            "inferscope_requests_in_flight", "Requests being served or waiting for the model.",
            registry=self.registry,
        )
        self.ttft = Histogram(
            "inferscope_ttft_seconds", "Time from request start to first token (includes queue).",
            buckets=LATENCY_BUCKETS, registry=self.registry,
        )
        self.latency = Histogram(
            "inferscope_request_latency_seconds", "Total request time.",
            buckets=LATENCY_BUCKETS, registry=self.registry,
        )
        info = Gauge("inferscope_model_info", "Loaded model.", ["model", "device"],
                     registry=self.registry)
        info.labels(model=model_name, device=device).set(1)
