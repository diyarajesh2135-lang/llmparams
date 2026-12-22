"""Save one JSON file per run, immediately after the run.

WHY a file per run (not one big CSV): Colab sessions disconnect, so each run is written the
moment it finishes, atomically (temp file then rename) so a crash can't leave a half-written
row. Different modules have different metrics, so JSON avoids the "CSV columns drift"
problem; `flatten()` turns rows into table-friendly dicts for pandas/Streamlit later.
"""

from __future__ import annotations

import json
import os
import re
from pathlib import Path
from typing import Any

SCHEMA_VERSION = 1


def _safe(name: str) -> str:
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", name)


def write_result(row: dict, results_dir: str | Path = "results") -> Path:
    """Write `row` to results/<timestamp>_<name>.json and return the path."""
    results_dir = Path(results_dir)
    results_dir.mkdir(parents=True, exist_ok=True)
    row = {"schema_version": SCHEMA_VERSION, **row}
    stamp = row["timestamp"].replace(":", "").replace("-", "")
    base = f"{stamp}_{_safe(row['name'])}"
    path = results_dir / f"{base}.json"
    # Never overwrite an earlier measurement (two runs can share a timestamp second).
    n = 2
    while path.exists():
        path = results_dir / f"{base}-{n}.json"
        n += 1
    tmp = path.with_suffix(".json.tmp")
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(row, f, indent=2)
    os.replace(tmp, path)  # atomic on the same filesystem
    return path


def load_results(results_dir: str | Path = "results") -> list[dict]:
    return [
        json.loads(p.read_text(encoding="utf-8")) for p in sorted(Path(results_dir).glob("*.json"))
    ]


def flatten(row: dict, prefix: str = "") -> dict[str, Any]:
    """{'a': {'b': 1}} -> {'a.b': 1}. Lists are kept as-is."""
    flat: dict[str, Any] = {}
    for k, v in row.items():
        key = f"{prefix}{k}"
        if isinstance(v, dict):
            flat.update(flatten(v, prefix=f"{key}."))
        else:
            flat[key] = v
    return flat
