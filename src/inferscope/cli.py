"""Command line.

    python -m inferscope run   --config configs/smoke_tiny.yaml
    python -m inferscope trace --model Qwen/Qwen2.5-0.5B-Instruct --prompt "..." --top-p 0.9
    python -m inferscope report --result results/<file>.json
    python -m inferscope plot quantization --results a.json b.json c.json --out charts
    python -m inferscope plot kv-cache --results results/<kv run>.json --out charts
    python -m inferscope plot speculative --results results/<spec run>.json --out charts
    python -m inferscope plot batching --results <hf run>.json <vllm run>.json --out charts
    python -m inferscope serve --model <hf repo id> --port 8000
"""

from __future__ import annotations

import argparse
import json
import sys

from inferscope.config import ModelCfg, load_config
from inferscope.results import write_result


def _fmt(x, spec: str = ".4g", none: str = "n/a") -> str:
    return none if x is None else format(x, spec)


def print_summary(row: dict) -> None:
    m = row["metrics"]
    gpu = row["env"]["gpu_name"] or "none (CPU)"
    print(f"\n== {row['name']} on {gpu} ==")
    if "sampling" in m:
        from inferscope.modules.sampling_experiment import render_table

        print(render_table(m["sampling"]))
        return
    if "kv_cache" in m:
        from inferscope.modules.kv_cache import render_summary

        print(render_summary(m["kv_cache"]))
        return
    if "batching" in m:
        from inferscope.modules.batching import render_comparison

        print(render_comparison([row]))
        return
    if "speculative" in m:
        from inferscope.modules.speculative import render_table as spec_table

        print(spec_table(m["speculative"]))
        return
    print(f"TTFT (median):        {_fmt(m['ttft_s'])} s")
    print(f"TPOT (median):        {_fmt(m['tpot_s'])} s")
    print(f"tokens/sec (median):  {_fmt(m['tokens_per_s'])}")
    mem = m["peak_gpu_memory_bytes"]
    print(f"peak GPU memory:      {'n/a (CPU run)' if mem is None else f'{mem / 2**30:.3f} GiB'}")
    print(f"weights size:         {m['weights_bytes'] / 2**30:.3f} GiB")
    if "quality" in m:
        q = m["quality"]
        print(f"perplexity:           {_fmt(m['perplexity'])}")
        print(f"factual exact/contains: {_fmt(q['factual_exact_match'])} / "
              f"{_fmt(q['factual_contains_match'])}  (n={q['n_factual']})")
        print(f"JSON valid/exact:       {_fmt(q['json_valid_rate'])} / "
              f"{_fmt(q['json_exact_match'])}  (n={q['n_extraction']})")


def cmd_run(args) -> int:
    from inferscope.runner import run_experiment

    cfg = load_config(args.config)
    row = run_experiment(cfg)
    path = write_result(row, args.results_dir)  # saved immediately, before anything else
    print_summary(row)
    print(f"\nSaved: {path}")
    return 0


def cmd_report(args) -> int:
    with open(args.result, encoding="utf-8") as f:
        row = json.load(f)
    print_summary(row)
    return 0


def _load_rows(paths: list[str]) -> list[dict]:
    rows = []
    for p in paths:
        with open(p, encoding="utf-8") as f:
            rows.append(json.load(f))
    return rows


def cmd_plot(args) -> int:
    from inferscope.analysis import charts

    out = args.out
    if args.kind == "quantization":
        from inferscope.modules.quantization import collect_points, render_table

        result = collect_points(_load_rows(args.results))
        print(render_table(result))
        for metric in ("perplexity", "factual_accuracy"):
            fig = charts.quality_vs_memory_fig(result, metric)
            for path in charts.save_figure(fig, f"{out}/quality_vs_memory_{metric}"):
                print(f"Wrote {path}")
    elif args.kind == "batching":
        from inferscope.modules.batching import collect, render_comparison

        rows = _load_rows(args.results)
        print(render_comparison(rows))
        for path in charts.save_figure(charts.batching_fig(collect(rows)), f"{out}/batching"):
            print(f"Wrote {path}")
    elif args.kind == "speculative":
        (row,) = _load_rows(args.results)
        spec = row["metrics"]["speculative"]
        for path in charts.save_figure(charts.speculative_fig(spec), f"{out}/speculative"):
            print(f"Wrote {path}")
    else:  # kv-cache
        (row,) = _load_rows(args.results)
        kv = row["metrics"]["kv_cache"]
        for name, fig in (
            ("kv_memory_vs_context", charts.kv_memory_fig(kv)),
            ("decode_latency_cache_on_off", charts.cache_latency_fig(kv["cache_on_off"])),
        ):
            for path in charts.save_figure(fig, f"{out}/{name}"):
                print(f"Wrote {path}")
    return 0


def cmd_serve(args) -> int:
    import uvicorn

    from inferscope.config import ModelCfg
    from inferscope.loaders import load_model
    from inferscope.serving.app import create_app
    from inferscope.serving.engine import HFEngine

    model, tokenizer, device = load_model(
        ModelCfg(name=args.model, dtype=args.dtype, device=args.device)
    )
    engine = HFEngine(model, tokenizer, device, args.model, use_chat_template=args.chat_template)
    app = create_app(engine, max_new_tokens_limit=args.max_new_tokens_limit)
    print(f"Serving {args.model} on {device} at http://{args.host}:{args.port}")
    uvicorn.run(app, host=args.host, port=args.port)
    return 0


def cmd_trace(args) -> int:
    from inferscope.loaders import load_model
    from inferscope.sampling import SamplingParams
    from inferscope.sampling.trace import trace_generation
    from inferscope.sampling.viewer import render_html, render_text

    params = SamplingParams(
        temperature=args.temperature, top_k=args.top_k, top_p=args.top_p, min_p=args.min_p,
        repetition_penalty=args.repetition_penalty,
        frequency_penalty=args.frequency_penalty, presence_penalty=args.presence_penalty,
    )
    model, tokenizer, device = load_model(ModelCfg(name=args.model, device=args.device))
    text, trace = trace_generation(
        model, tokenizer, device, args.prompt, params, args.max_new_tokens,
        seed=args.seed, use_chat_template=args.chat_template,
    )
    print(render_text(trace, params))
    print("Generated:", ascii(text))
    if args.html:
        with open(args.html, "w", encoding="utf-8") as f:
            f.write(render_html(trace, params, args.prompt))
        print(f"Wrote {args.html}")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="inferscope")
    sub = parser.add_subparsers(dest="command", required=True)

    run = sub.add_parser("run", help="run one experiment from a YAML config")
    run.add_argument("--config", required=True, help="path to a YAML config")
    run.add_argument("--results-dir", default="results", help="where to write the result row")
    run.set_defaults(func=cmd_run)

    rep = sub.add_parser("report", help="print the summary/table of a saved result row")
    rep.add_argument("--result", required=True, help="path to a results/*.json file")
    rep.set_defaults(func=cmd_report)

    pl = sub.add_parser("plot", help="make charts from saved result rows")
    pl.add_argument("kind", choices=["quantization", "kv-cache", "speculative", "batching"])
    pl.add_argument("--results", nargs="+", required=True, help="result JSON file(s)")
    pl.add_argument("--out", default="charts", help="output folder")
    pl.set_defaults(func=cmd_plot)

    sv = sub.add_parser("serve", help="HTTP server with streaming, /health and /metrics")
    sv.add_argument("--model", required=True)
    sv.add_argument("--host", default="127.0.0.1", help="use 0.0.0.0 to accept outside connections")
    sv.add_argument("--port", type=int, default=8000)
    sv.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda"])
    sv.add_argument("--dtype", default="auto", choices=["auto", "float16", "float32"])
    sv.add_argument("--chat-template", action="store_true", help="for *-Instruct models")
    sv.add_argument("--max-new-tokens-limit", type=int, default=256)
    sv.set_defaults(func=cmd_serve)

    tr = sub.add_parser("trace", help="token probability viewer for one prompt")
    tr.add_argument("--model", required=True)
    tr.add_argument("--prompt", required=True)
    tr.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda"])
    tr.add_argument("--max-new-tokens", type=int, default=20)
    tr.add_argument("--temperature", type=float, default=1.0, help="0 = greedy")
    tr.add_argument("--top-k", type=int, default=0)
    tr.add_argument("--top-p", type=float, default=1.0)
    tr.add_argument("--min-p", type=float, default=0.0)
    tr.add_argument("--repetition-penalty", type=float, default=1.0)
    tr.add_argument("--frequency-penalty", type=float, default=0.0)
    tr.add_argument("--presence-penalty", type=float, default=0.0)
    tr.add_argument("--seed", type=int, default=0)
    tr.add_argument("--chat-template", action="store_true", help="for *-Instruct models")
    tr.add_argument("--html", help="also write a standalone HTML page to this path")
    tr.set_defaults(func=cmd_trace)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
