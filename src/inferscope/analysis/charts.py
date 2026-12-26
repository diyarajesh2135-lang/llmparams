"""Plotly charts. plotly is an optional dependency: pip install -e ".[viz]"."""

from __future__ import annotations

from pathlib import Path

GIB = 2**30
MIB = 2**20


def _go():
    try:
        import plotly.graph_objects as go
    except ImportError as e:  # pragma: no cover - message only
        raise RuntimeError('plotly is needed for charts: pip install -e ".[viz]"') from e
    return go


def quality_vs_memory_fig(result: dict, metric: str = "perplexity"):
    """Scatter: memory (x) vs quality (y), one labelled point per config, knee highlighted."""
    go = _go()
    pts = result["points"]
    better = {"perplexity": "lower is better", "factual_accuracy": "higher is better"}[metric]
    fig = go.Figure(
        go.Scatter(
            x=[p["memory_bytes"] / GIB for p in pts],
            y=[p[metric] for p in pts],
            mode="markers+text+lines",
            text=[p["label"] for p in pts],
            textposition="top center",
            line={"dash": "dot", "color": "#999"},
            marker={"size": 12},
            name="configs",
        )
    )
    knee = next((p for p in pts if p["label"] == result["knee"]), None)
    if knee is not None:
        fig.add_trace(
            go.Scatter(
                x=[knee["memory_bytes"] / GIB], y=[knee[metric]], mode="markers",
                marker={"size": 22, "symbol": "star", "color": "#e8590c"}, name="knee",
            )
        )
    fig.update_layout(
        title=f"Quality vs memory ({metric}, {better})",
        xaxis_title=f"{result['memory_kind']} (GiB)",
        yaxis_title=metric.replace("_", " "),
    )
    return fig


def kv_memory_fig(kv: dict):
    """KV cache size vs context length: measured points, formula line, and the no-GQA line."""
    go = _go()
    rows = [r for r in kv["context_scaling"] if "kv_cache_bytes_measured" in r]
    x = [r["cache_seq_len"] for r in rows]
    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=x, y=[r["kv_cache_bytes_formula"] / MIB for r in rows], mode="lines",
        name="formula: 2 x layers x KV heads x head_dim x seq x bytes",
    ))
    fig.add_trace(go.Scatter(
        x=x, y=[r["kv_cache_bytes_measured"] / MIB for r in rows], mode="markers",
        marker={"size": 11}, name="measured",
    ))
    shape = kv["model_shape"]
    if shape["kv_heads"] != shape["attention_heads"]:
        fig.add_trace(go.Scatter(
            x=x, y=[r["kv_cache_bytes_formula_if_mha"] / MIB for r in rows], mode="lines",
            line={"dash": "dash"},
            name=f"formula if no GQA ({shape['attention_heads']} KV heads instead of "
            f"{shape['kv_heads']})",
        ))
    fig.update_layout(
        title="KV cache memory vs sequence length",
        xaxis_title="sequence length in cache (tokens)", yaxis_title="KV cache (MiB)",
    )
    return fig


def cache_latency_fig(on_off: dict):
    """Per-step decode latency with and without the cache."""
    go = _go()
    fig = go.Figure()
    for key, name in (("with_cache", "KV cache on"), ("without_cache", "KV cache off")):
        steps = on_off[key]["step_times_s"]
        fig.add_trace(go.Scatter(
            x=list(range(1, len(steps) + 1)), y=[s * 1000 for s in steps], mode="lines", name=name,
        ))
    fig.update_layout(
        title=f"Decode step latency (prompt {on_off['prompt_tokens']} tokens)",
        xaxis_title="decode step", yaxis_title="latency per token (ms)",
    )
    return fig


def speculative_fig(result: dict):
    """Two panels: speed-up and acceptance rate vs k, one line per prompt type."""
    from plotly.subplots import make_subplots

    go = _go()
    fig = make_subplots(rows=1, cols=2, subplot_titles=("Speed-up vs k", "Acceptance rate vs k"))
    types = sorted({c["prompt_type"] for c in result["cells"]})
    for t in types:
        cells = sorted((c for c in result["cells"] if c["prompt_type"] == t), key=lambda c: c["k"])
        ks = [c["k"] for c in cells]
        fig.add_trace(go.Scatter(x=ks, y=[c["speedup"] for c in cells], mode="lines+markers",
                                 name=t, legendgroup=t), row=1, col=1)
        fig.add_trace(go.Scatter(x=ks, y=[c["acceptance_rate"] for c in cells],
                                 mode="lines+markers", name=t, legendgroup=t, showlegend=False),
                      row=1, col=2)
    fig.add_hline(y=1.0, line_dash="dot", line_color="#999", row=1, col=1)
    fig.update_xaxes(title_text="draft tokens per round (k)")
    fig.update_yaxes(title_text="x faster than target alone", row=1, col=1)
    fig.update_yaxes(title_text="accepted / drafted", range=[0, 1], row=1, col=2)
    fig.update_layout(title=f"Speculative decoding (draft: {result['draft_model']})")
    return fig


def batching_fig(engines: dict[str, dict]):
    """Throughput and batch latency vs concurrency, one line per engine."""
    from plotly.subplots import make_subplots

    go = _go()
    fig = make_subplots(rows=1, cols=2, subplot_titles=("Throughput", "Batch latency"))
    for name, e in sorted(engines.items()):
        cells = [c for c in e["cells"] if "error" not in c]
        xs = [c["concurrency"] for c in cells]
        fig.add_trace(go.Scatter(x=xs, y=[c["tokens_per_s"] for c in cells],
                                 mode="lines+markers", name=name, legendgroup=name), row=1, col=1)
        fig.add_trace(go.Scatter(x=xs, y=[c["batch_latency_s"] for c in cells],
                                 mode="lines+markers", name=name, legendgroup=name,
                                 showlegend=False), row=1, col=2)
    fig.update_xaxes(title_text="concurrent requests", type="log")
    fig.update_yaxes(title_text="generated tokens / s", row=1, col=1)
    fig.update_yaxes(title_text="seconds for the whole batch", row=1, col=2)
    fig.update_layout(title="Batching: tokens/s and latency vs concurrency")
    return fig


def save_figure(fig, base: str | Path) -> list[Path]:
    """Write `<base>.html` (interactive). Also `<base>.png` if the kaleido package works."""
    base = Path(base)
    base.parent.mkdir(parents=True, exist_ok=True)
    written = []
    html = base.with_suffix(".html")
    fig.write_html(str(html), include_plotlyjs="cdn")
    written.append(html)
    try:
        png = base.with_suffix(".png")
        fig.write_image(str(png))
        written.append(png)
    except Exception:  # noqa: BLE001 - PNG export needs kaleido + a browser; HTML is enough
        pass
    return written
