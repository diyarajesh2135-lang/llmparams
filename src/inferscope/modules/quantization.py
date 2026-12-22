"""Module 2: compare result rows from FP16 / INT8 / NF4 runs.

Each run is an ordinary `baseline` experiment with a different `model.quant`; this module
only reads the saved rows and turns them into a table, plain-sentence findings and a knee.
"""

from __future__ import annotations

from inferscope.analysis.knee import find_knee

GIB = 2**30


def _label(row: dict) -> str:
    m = row["metrics"]
    return m["dtype"] if m["quant"] == "none" else m["quant"]


def collect_points(rows: list[dict]) -> dict:
    """Turn baseline result rows into comparable points (sorted by memory, largest first)."""
    if len(rows) < 2:
        raise ValueError("need at least two result rows to compare")
    for r in rows:
        if r.get("experiment", "baseline") != "baseline" or "quality" not in r["metrics"]:
            raise ValueError(f"row {r['name']!r} is not a baseline run with quality evaluation")

    use_peak = all(r["metrics"]["peak_gpu_memory_bytes"] is not None for r in rows)
    points = []
    for r in rows:
        m, q = r["metrics"], r["metrics"]["quality"]
        points.append(
            {
                "label": _label(r),
                "name": r["name"],
                "device": r["device"],
                "gpu": r["env"]["gpu_name"],
                "memory_bytes": m["peak_gpu_memory_bytes"] if use_peak else m["weights_bytes"],
                "weights_bytes": m["weights_bytes"],
                "weights_bytes_formula": m["weights_bytes_formula"],
                "perplexity": m["perplexity"],
                "factual_accuracy": q["factual_contains_match"],
                "n_factual": q["n_factual"],
                "json_valid_rate": q["json_valid_rate"],
                "ttft_s": m["ttft_s"],
                "tokens_per_s": m["tokens_per_s"],
            }
        )
    points.sort(key=lambda p: -p["memory_bytes"])

    # Reference = the FP16 run if present, else the most memory-hungry one.
    ref = next((p for p in points if p["label"] == "float16"), points[0])
    knee = find_knee([(p["memory_bytes"], p["perplexity"]) for p in points])
    return {
        "memory_kind": "peak GPU memory" if use_peak else "weights size (no GPU peak recorded)",
        "points": points,
        "reference": ref["label"],
        "knee": None if knee is None else points[knee]["label"],
    }


def findings(result: dict) -> list[str]:
    """One plain sentence per non-reference config, using only the measured values."""
    ref = next(p for p in result["points"] if p["label"] == result["reference"])
    out = []
    for p in result["points"]:
        if p is ref:
            continue
        saving = (1 - p["memory_bytes"] / ref["memory_bytes"]) * 100
        acc = (p["factual_accuracy"] - ref["factual_accuracy"]) * 100
        ppl = (p["perplexity"] / ref["perplexity"] - 1) * 100
        speed = (p["tokens_per_s"] / ref["tokens_per_s"] - 1) * 100
        out.append(
            f"{p['label']} changed {result['memory_kind']} by {-saving:+.1f}% vs {ref['label']}, "
            f"factual accuracy by {acc:+.1f} points (n={p['n_factual']}), perplexity by "
            f"{ppl:+.1f}% and tokens/sec by {speed:+.1f}%."
        )
    return out


def render_table(result: dict) -> str:
    ref = next(p for p in result["points"] if p["label"] == result["reference"])
    lines = [
        f"Memory column = {result['memory_kind']}. Reference = {result['reference']}.",
        "",
        "| config | memory GiB | vs ref | weights GiB (measured) | weights GiB (formula) "
        "| measured/formula | perplexity | factual acc | JSON valid | TTFT s | tok/s | knee |",
        "|---|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    for p in result["points"]:
        saving = (1 - p["memory_bytes"] / ref["memory_bytes"]) * 100
        lines.append(
            f"| {p['label']} | {p['memory_bytes'] / GIB:.3f} | {-saving:+.1f}% "
            f"| {p['weights_bytes'] / GIB:.3f} | {p['weights_bytes_formula'] / GIB:.3f} "
            f"| {p['weights_bytes'] / p['weights_bytes_formula']:.3f} | {p['perplexity']:.3f} "
            f"| {p['factual_accuracy']:.3f} | {p['json_valid_rate']:.3f} | {p['ttft_s']:.4f} "
            f"| {p['tokens_per_s']:.2f} | {'<- knee' if p['label'] == result['knee'] else ''} |"
        )
    lines += ["", *[f"- {s}" for s in findings(result)]]
    if result["knee"] is None:
        lines.append("- No knee: no config beats a straight-line memory/quality trade-off.")
    else:
        lines.append(f"- Knee (biggest saving for least perplexity increase): {result['knee']}.")
    return "\n".join(lines)
