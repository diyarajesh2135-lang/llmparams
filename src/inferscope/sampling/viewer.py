"""Token probability viewer: text and standalone-HTML renderings of a Sampler trace.

For every generated step it shows the top candidates, their probability, which survived
the top-k / top-p / min-p cut, and which token was actually picked. This makes the
difference between the filters visible instead of abstract.
"""

from __future__ import annotations

import html

from inferscope.sampling.params import SamplingParams
from inferscope.sampling.sampler import StepTrace


def _params_line(p: SamplingParams) -> str:
    parts = [f"temperature={p.temperature}"]
    if p.top_k:
        parts.append(f"top_k={p.top_k}")
    if p.top_p < 1:
        parts.append(f"top_p={p.top_p}")
    if p.min_p:
        parts.append(f"min_p={p.min_p}")
    if p.repetition_penalty != 1:
        parts.append(f"repetition_penalty={p.repetition_penalty}")
    if p.frequency_penalty:
        parts.append(f"frequency_penalty={p.frequency_penalty}")
    if p.presence_penalty:
        parts.append(f"presence_penalty={p.presence_penalty}")
    return ", ".join(parts)


def render_text(trace: list[StepTrace], params: SamplingParams) -> str:
    """Plain-text table per step. Uses ascii() on token text so any console can print it."""
    lines = [f"Settings: {_params_line(params)}", ""]
    for st in trace:
        lines.append(
            f"Step {st.step}: chose {ascii(st.chosen_text)} "
            f"(rank {st.chosen_rank} by probability; {st.n_kept} tokens survived the filters)"
        )
        for c in st.candidates:
            status = "kept" if c.kept else f"CUT by {c.cut_by}"
            mark = "<- chosen" if c.chosen else ""
            lines.append(
                f"   {c.rank:>3}. {ascii(c.text):<16} p={c.prob:7.4f}  "
                f"sampled-from p={c.final_prob:7.4f}  {status:<14} {mark}"
            )
        lines.append("")
    return "\n".join(lines)


_CSS = """
body{font-family:system-ui,sans-serif;max-width:900px;margin:2em auto;padding:0 1em;color:#222}
.step{border:1px solid #ddd;border-radius:8px;margin:1em 0;padding:.6em 1em}
.step h3{margin:.2em 0;font-size:1em}
table{border-collapse:collapse;width:100%;font-size:.9em}
td{padding:2px 6px;vertical-align:middle}
td.tok{font-family:monospace;white-space:pre;width:140px}
.bar{height:14px;border-radius:3px;background:#2f9e44}
.cut .bar{background:#bbb}
.cut{color:#888}
.chosen td.tok{font-weight:bold}
.chosen{background:#fff4d6}
.tag{font-size:.8em;color:#a33}
.gen{font-family:monospace;background:#f4f4f4;padding:.6em;border-radius:6px;white-space:pre-wrap}
"""


def render_html(
    trace: list[StepTrace], params: SamplingParams, prompt: str, title: str = "Token probabilities"
) -> str:
    """A self-contained HTML page (no external files). Green bar = survived, grey = cut."""
    esc = html.escape
    generated = "".join(st.chosen_text for st in trace)
    out = [
        f"<!doctype html><html><head><meta charset='utf-8'><title>{esc(title)}</title>",
        f"<style>{_CSS}</style></head><body>",
        f"<h1>{esc(title)}</h1><p><b>Settings:</b> {esc(_params_line(params))}</p>",
        f"<p><b>Prompt:</b></p><div class='gen'>{esc(prompt)}</div>",
        f"<p><b>Generated:</b></p><div class='gen'>{esc(generated)}</div>",
    ]
    for st in trace:
        out.append(
            f"<div class='step'><h3>Step {st.step}: chose <code>{esc(repr(st.chosen_text))}</code> "
            f"&mdash; rank {st.chosen_rank}, {st.n_kept} tokens survived the filters</h3><table>"
        )
        for c in st.candidates:
            cls = ("cut " if not c.kept else "") + ("chosen" if c.chosen else "")
            tag = f"<span class='tag'>cut by {c.cut_by}</span>" if not c.kept else ""
            out.append(
                f"<tr class='{cls.strip()}'><td class='tok'>{esc(repr(c.text))}</td>"
                f"<td style='width:55%'>"
                f"<div class='bar' style='width:{c.prob * 100:.2f}%'></div></td>"
                f"<td>{c.prob * 100:.1f}%</td><td>{tag}</td></tr>"
            )
        out.append("</table></div>")
    out.append("</body></html>")
    return "\n".join(out)
