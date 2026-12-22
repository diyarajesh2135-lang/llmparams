"""Command line: `python -m inferscope run --config configs/smoke_tiny.yaml`."""

from __future__ import annotations

import argparse
import sys

from inferscope.config import load_config
from inferscope.results import write_result
from inferscope.runner import run_experiment


def _fmt(x, spec: str = ".4g", none: str = "n/a") -> str:
    return none if x is None else format(x, spec)


def print_summary(row: dict) -> None:
    m = row["metrics"]
    gpu = row["env"]["gpu_name"] or "none (CPU)"
    print(f"\n== {row['name']} on {gpu} ==")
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


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="inferscope")
    sub = parser.add_subparsers(dest="command", required=True)
    run = sub.add_parser("run", help="run one experiment from a YAML config")
    run.add_argument("--config", required=True, help="path to a YAML config")
    run.add_argument("--results-dir", default="results", help="where to write the result row")
    args = parser.parse_args(argv)

    cfg = load_config(args.config)
    row = run_experiment(cfg)
    path = write_result(row, args.results_dir)  # saved immediately, before anything else
    print_summary(row)
    print(f"\nSaved: {path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
