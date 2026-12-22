"""Module 1 experiment: how do decoding settings change accuracy, consistency, diversity?

For each setting we run every prompt `repeats` times with different seeds and measure:

factual prompts (one right answer):
    accuracy     did the first line of the answer contain the known answer?
    consistency  how often do the repeats agree with the most common answer?
creative prompts (open-ended):
    distinct_1/2 unique words / bigrams pooled over the repeats of one prompt (diversity
                 ACROSS samples; higher = more varied)
    repetition   share of repeated trigrams INSIDE one answer (looping; lower is better)
    consistency  same definition as above (for creative text you usually want it LOW)
"""

from __future__ import annotations

import dataclasses
import time

from inferscope.config import EvalCfg, SamplingExpCfg
from inferscope.evaluate import format_prompt, load_eval_set
from inferscope.generation import decode_ids, encode_prompt
from inferscope.metrics import diversity as dv
from inferscope.metrics import quality
from inferscope.sampling import Sampler, SamplingParams


def generate_samples(
    model, tokenizer, device: str, prompt_text: str, params: SamplingParams,
    repeats: int, max_new_tokens: int, base_seed: int, use_chat_template: bool,
) -> list[str]:
    """Generate `repeats` independent samples of one prompt, each with its own seed."""
    ids = encode_prompt(tokenizer, prompt_text, use_chat_template, device)
    prompt_list = ids[0].tolist()
    outs = []
    for r in range(repeats):
        sampler = Sampler(params, prompt_list, seed=base_seed + r)
        new_ids, _ = decode_ids(
            model, ids, max_new_tokens, eos_id=tokenizer.eos_token_id, choose=sampler
        )
        outs.append(tokenizer.decode(new_ids, skip_special_tokens=True).strip())
    return outs


def _first_line(text: str) -> str:
    return text.splitlines()[0] if text else ""


def run_sampling_experiment(
    model, tokenizer, device: str, cfg: SamplingExpCfg, eval_cfg: EvalCfg
) -> dict:
    items = load_eval_set(eval_cfg.path)
    factual = [i for i in items if i["category"] == "factual"][: cfg.factual_limit]
    creative = [i for i in items if i["category"] == "open"][: cfg.creative_limit]
    chat = eval_cfg.use_chat_template

    results = []
    for setting in cfg.settings:
        t0 = time.perf_counter()
        p = setting.params

        # ---- factual ----
        correct_c, correct_e, cons = [], [], []
        factual_outputs = {}
        for idx, it in enumerate(factual):
            outs = generate_samples(
                model, tokenizer, device, format_prompt(it, chat), p, cfg.repeats,
                cfg.max_new_tokens_factual, cfg.seed + 1000 * idx, chat,
            )
            factual_outputs[it["id"]] = outs
            lines = [_first_line(o) for o in outs]
            correct_c += [quality.contains_match(x, it["answers"]) for x in lines]
            correct_e += [quality.exact_match(x, it["answers"]) for x in lines]
            cons.append(dv.consistency(lines))

        # ---- creative ----
        d1, d2, rep, ccons, length = [], [], [], [], []
        creative_outputs = {}
        for idx, it in enumerate(creative):
            outs = generate_samples(
                model, tokenizer, device, it["prompt"], p, cfg.repeats,
                cfg.max_new_tokens_creative, cfg.seed + 1000 * idx, chat,
            )
            creative_outputs[it["id"]] = outs
            d1.append(dv.distinct_n(outs, 1))
            d2.append(dv.distinct_n(outs, 2))
            rep += [dv.repetition_rate(o, 3) for o in outs]
            ccons.append(dv.consistency(outs))
            length += [float(len(dv.words(o))) for o in outs]

        def rate(xs: list[bool]) -> float | None:
            return sum(xs) / len(xs) if xs else None

        results.append(
            {
                "setting": setting.name,
                "params": dataclasses.asdict(p),
                "seconds": time.perf_counter() - t0,
                "factual": {
                    "n_prompts": len(factual),
                    "samples_per_prompt": cfg.repeats,
                    "accuracy_contains": rate(correct_c),
                    "accuracy_exact": rate(correct_e),
                    "consistency": dv.mean(cons),
                },
                "creative": {
                    "n_prompts": len(creative),
                    "samples_per_prompt": cfg.repeats,
                    "distinct_1": dv.mean(d1),
                    "distinct_2": dv.mean(d2),
                    "repetition_rate": dv.mean(rep),
                    "consistency": dv.mean(ccons),
                    "mean_words": dv.mean(length),
                },
                # Raw outputs are kept so every number above can be audited by reading them.
                "outputs": {"factual": factual_outputs, "creative": creative_outputs},
            }
        )

    return {
        "repeats": cfg.repeats,
        "seed": cfg.seed,
        "max_repetition_rate": cfg.max_repetition_rate,
        "settings": results,
    }


# ---------------------------------------------------------------- reporting

def _f(x: float | None, digits: int = 3) -> str:
    return "n/a" if x is None else f"{x:.{digits}f}"


def best_settings(result: dict) -> dict:
    """Pick a setting per task using explicit, simple rules (printed with the table).

    factual : highest accuracy; ties broken by higher consistency.
    creative: highest distinct_2 among settings whose repetition_rate <= max_repetition_rate
              (a setting that loops is not 'diverse', it is broken).
    Returns names, or None where no setting qualifies / data is missing.
    """
    s = result["settings"]
    fac = [x for x in s if x["factual"]["accuracy_contains"] is not None]
    best_fac = max(
        fac, key=lambda x: (x["factual"]["accuracy_contains"], x["factual"]["consistency"] or 0),
        default=None,
    )
    ok = [
        x for x in s
        if x["creative"]["distinct_2"] is not None
        and (x["creative"]["repetition_rate"] or 0) <= result["max_repetition_rate"]
    ]
    best_cre = max(ok, key=lambda x: x["creative"]["distinct_2"], default=None)
    return {
        "factual": best_fac["setting"] if best_fac else None,
        "creative": best_cre["setting"] if best_cre else None,
    }


def render_table(result: dict) -> str:
    """Markdown 'which setting for which task' table, generated only from measured values."""
    best = best_settings(result)
    lines = [
        f"Samples per prompt: {result['repeats']}. Seeds start at {result['seed']}.",
        "",
        "| setting | factual acc (contains) | factual acc (exact) | factual consistency "
        "| creative distinct-2 | creative repetition | creative consistency |",
        "|---|---|---|---|---|---|---|",
    ]
    for x in result["settings"]:
        f, c = x["factual"], x["creative"]
        lines.append(
            f"| {x['setting']} | {_f(f['accuracy_contains'])} | {_f(f['accuracy_exact'])} "
            f"| {_f(f['consistency'])} | {_f(c['distinct_2'])} | {_f(c['repetition_rate'])} "
            f"| {_f(c['consistency'])} |"
        )
    lines += [
        "",
        f"Best for factual tasks: **{best['factual']}** (highest accuracy, ties by consistency).",
        f"Best for creative tasks: **{best['creative']}** (highest distinct-2 with repetition "
        f"<= {result['max_repetition_rate']}).",
    ]
    return "\n".join(lines)
