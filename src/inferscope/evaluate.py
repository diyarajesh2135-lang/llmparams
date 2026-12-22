"""Run the fixed evaluation set (Module 6) and score it.

Every module reports quality from THIS set so comparisons are fair. Phase 1 scores:
- factual:    exact-match and contains-match accuracy
- extraction: JSON validity rate and exact-JSON-match rate
- open:       not scored yet (needs an LLM judge, added later)
"""

from __future__ import annotations

import json
from pathlib import Path

from inferscope.config import EvalCfg
from inferscope.generation import decode_ids, encode_prompt
from inferscope.metrics import quality


def load_eval_set(path: str | Path) -> list[dict]:
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def format_prompt(item: dict, use_chat_template: bool) -> str:
    """Wrap a raw item in a plain instruction. Same wording for every model."""
    if item["category"] == "factual":
        if use_chat_template:
            return f"{item['prompt']}\nAnswer with only the answer, as briefly as possible."
        return f"Question: {item['prompt']}\nAnswer with only the answer.\nAnswer:"
    if item["category"] == "extraction":
        keys = ", ".join(item["keys"])
        instr = f"Extract the information as a JSON object with the keys: {keys}. Output only JSON."
        if use_chat_template:
            return f"{instr}\nText: {item['prompt']}"
        return f"{instr}\nText: {item['prompt']}\nJSON:"
    raise ValueError(f"Cannot format category {item['category']!r}")


def _generate_text(model, tokenizer, prompt: str, cfg: EvalCfg, device: str) -> str:
    ids = encode_prompt(tokenizer, prompt, cfg.use_chat_template, device)
    new_ids, _ = decode_ids(
        model, ids, cfg.max_new_tokens, eos_id=tokenizer.eos_token_id
    )
    return tokenizer.decode(new_ids, skip_special_tokens=True).strip()


def _first_json_object(text: str) -> str:
    """Base models keep talking after the JSON; keep only the first {...} block."""
    start = text.find("{")
    if start == -1:
        return text
    depth = 0
    for i in range(start, len(text)):
        if text[i] == "{":
            depth += 1
        elif text[i] == "}":
            depth -= 1
            if depth == 0:
                return text[start : i + 1]
    return text[start:]


def run_eval(model, tokenizer, device: str, cfg: EvalCfg) -> dict:
    items = load_eval_set(cfg.path)
    by_cat: dict[str, list[dict]] = {}
    for it in items:
        by_cat.setdefault(it["category"], []).append(it)
    if cfg.limit_per_category is not None:
        by_cat = {c: v[: cfg.limit_per_category] for c, v in by_cat.items()}

    factual = by_cat.get("factual", [])
    extraction = by_cat.get("extraction", [])

    records = []
    n_exact = n_contains = 0
    for it in factual:
        prompt = format_prompt(it, cfg.use_chat_template)
        out = _generate_text(model, tokenizer, prompt, cfg, device)
        # Models often continue with a new line ("Q: ..."); the answer is the first line.
        first_line = out.splitlines()[0] if out else ""
        em = quality.exact_match(first_line, it["answers"])
        cm = quality.contains_match(first_line, it["answers"])
        n_exact += em
        n_contains += cm
        records.append({"id": it["id"], "output": out, "exact": em, "contains": cm})

    n_valid = n_match = 0
    for it in extraction:
        prompt = format_prompt(it, cfg.use_chat_template)
        out = _generate_text(model, tokenizer, prompt, cfg, device)
        js = _first_json_object(out)
        valid = quality.json_valid(js)
        match = quality.json_matches(js, it["expected"])
        n_valid += valid
        n_match += match
        records.append({"id": it["id"], "output": out, "json_valid": valid, "json_match": match})

    def rate(n: int, total: int) -> float | None:
        return n / total if total else None

    return {
        "n_factual": len(factual),
        "n_extraction": len(extraction),
        "factual_exact_match": rate(n_exact, len(factual)),
        "factual_contains_match": rate(n_contains, len(factual)),
        "json_valid_rate": rate(n_valid, len(extraction)),
        "json_exact_match": rate(n_match, len(extraction)),
        "records": records,  # raw outputs, so every score can be audited by reading them
    }
