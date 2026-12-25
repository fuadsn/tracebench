"""Static HTML reports. All trace content is escaped before interpolation."""

from __future__ import annotations

import json
from collections.abc import Iterable, Sequence
from html import escape
from typing import Any

from .diff import CallDiff, DiffResult, Number, RunSummary, compare_runs, summarize_run
from .replay import AssertionResult, CaseResult, ReplayEvent, replay_trace
from .schema import ToolCall, Trace
from .suite import Suite

_STYLE = """
:root{color-scheme:light dark;--bg:#f6f7f5;--paper:#fff;--ink:#172526;--muted:#506161;
  --line:#ccd5d2;--base:#416ab3;--cand:#a35919;--ok:#186447;--bad:#a33236;
  --sans:system-ui,-apple-system,sans-serif;--mono:ui-monospace,SFMono-Regular,Consolas,monospace}
@media(prefers-color-scheme:dark){:root{--bg:#111919;--paper:#1a2424;--ink:#e4eeeb;
  --muted:#abbbb6;--line:#3a4b48;--base:#87b0fa;--cand:#ecab72;--ok:#82d6b3;--bad:#ffa0a0}}
*{box-sizing:border-box}body{margin:0;background:var(--bg);color:var(--ink);
  font:15px/1.5 var(--sans);font-variant-numeric:tabular-nums}
main,.top{width:min(1120px,92%);margin:auto}.top{display:flex;gap:1rem;align-items:center;
  justify-content:space-between;padding:1rem 0;border-bottom:1px solid var(--line)}
.brand,code,pre,svg text{font-family:var(--mono)}.brand{font-weight:750;letter-spacing:-.04em}
nav{display:flex;flex-wrap:wrap;gap:1rem}a{color:var(--muted);text-underline-offset:.23em}
a:focus-visible,summary:focus-visible{outline:2px solid var(--base);outline-offset:3px}
header{padding:2.3rem 0 1rem}h1,h2,h3,p,figure{margin:0}
h1{font-size:clamp(2rem,5vw,3.25rem);letter-spacing:-.055em;line-height:1.15}
h2{font-size:1.35rem;letter-spacing:-.03em;margin-bottom:.7rem}h3{font-size:1rem;margin:.8rem 0 .4rem}
.sub,.note,figcaption{color:var(--muted)}.sub{margin-top:.5rem}.note,figcaption{font-size:.88rem}
section{margin:1.5rem 0 2.2rem;scroll-margin-top:1rem}.cards{display:grid;
  grid-template-columns:repeat(auto-fit,minmax(min(100%,190px),1fr));gap:.75rem}
.card,figure,details,.gate{background:var(--paper);border:1px solid var(--line);border-radius:8px}
.card{padding:1rem}.card h3{margin:0;font-size:.85rem;color:var(--muted);font-weight:550}
.value{font:650 clamp(1.35rem,3vw,1.9rem)/1.6 var(--mono);letter-spacing:-.045em}
.gate{margin:.8rem 0;padding:.75rem 1rem;border-left:4px solid var(--ok)}
.gate.failed{border-left-color:var(--bad)}.gate ul{margin:.25rem 0;padding-left:1.3rem}
figure{margin:1rem 0;padding:1rem}figcaption{margin-bottom:.4rem}
svg{width:100%;height:auto;max-height:210px;display:block}svg text{fill:var(--muted);font-size:12px}
.axis{stroke:var(--line)}.baseline{fill:var(--base)}.candidate{fill:var(--cand)}
.legend{display:flex;gap:1rem;color:var(--muted);font-size:.85rem}.legend span::before{
  content:"";display:inline-block;width:.75rem;height:.65rem;margin-right:.35rem;background:var(--base)}
.legend .second::before{background:var(--cand)}details{margin:.55rem 0;padding:.7rem .9rem}
summary{cursor:pointer;font-weight:600;overflow-wrap:anywhere}summary .note{margin-left:.7rem;font-weight:450}
.scroll{overflow-x:auto}table{width:100%;border-collapse:collapse;margin:.5rem 0;font-size:.9rem}
th,td{padding:.5rem .65rem;text-align:left;vertical-align:top;border-bottom:1px solid var(--line)}
th{color:var(--muted);font-size:.8rem}td{overflow-wrap:anywhere}pre{white-space:pre-wrap;
  overflow-wrap:anywhere;margin:.15rem 0;font-size:.8rem}.pass{color:var(--ok)}.fail{color:var(--bad)}
.op{font:600 .8rem var(--mono)}.side td:nth-child(n+2){width:40%}.side tr.changed{background:var(--bg)}
@media(max-width:600px){.top{align-items:start}.top nav{justify-content:flex-end;gap:.3rem .7rem}
  header{padding-top:1.5rem}.cards{grid-template-columns:1fr 1fr}.card{padding:.75rem}
  .wide{min-width:510px}th,td{padding:.45rem}.note{font-size:.8rem}}
@media print{body{background:white;color:black}.top nav{display:none}details,figure,.card{break-inside:avoid}}
"""

_METRICS = {
    "trace_count": "Traces", "latency_p50_ms": "Median latency", "latency_p95_ms": "p95 latency",
    "total_prompt_tokens": "Prompt tokens", "mean_prompt_tokens": "Mean prompt tokens",
    "total_completion_tokens": "Completion tokens", "mean_completion_tokens": "Mean completion tokens",
    "total_tokens": "Total tokens", "mean_tokens": "Mean tokens", "total_cost_usd": "Total cost",
    "mean_cost_usd": "Mean cost", "pass_rate_pct": "Pass rate",
}


def _fmt(key: str, value: Number) -> str:
    if key.endswith("_usd"):
        return f"${value:,.6f}"
    if key.endswith("_pct"):
        return f"{value:.2f}%"
    if key.endswith("_ms"):
        return f"{value:,.1f} ms"
    return f"{value:,}" if isinstance(value, int) else f"{value:,.2f}"


def _code(value: Any) -> str:
    raw = json.dumps(value, ensure_ascii=False, sort_keys=True)
    return f"<pre>{escape(raw)}</pre>"


def _badge(passed: bool) -> str:
    return '<strong class="pass">PASS</strong>' if passed else '<strong class="fail">FAIL</strong>'


def _table(headings: Sequence[str], rows: Iterable[str], style: str = "") -> str:
    head = "".join(f'<th scope="col">{h}</th>' for h in headings)
    return (f'<div class="scroll"><table class="{style}"><thead><tr>{head}</tr></thead>'
            f'<tbody>{"".join(rows)}</tbody></table></div>')


def _delta(diff: DiffResult, key: str) -> str:
    metric = diff.metrics[key]
    if key == "pass_rate_pct":
        return f"{metric.delta:+.2f} pp"
    return "n/a" if metric.delta_pct is None else f"{metric.delta_pct:+.2f}%"


def _cards(summary: RunSummary, diff: DiffResult | None) -> str:
    cards: list[str] = []
    for key in ("latency_p95_ms", "total_tokens", "total_cost_usd", "pass_rate_pct"):
        value = _fmt(key, summary.metrics[key])
        note = ""
        if diff is not None:
            first = _fmt(key, diff.baseline.metrics[key])
            note = f'<div class="note">Baseline {first} · {_delta(diff, key)}</div>'
        cards.append(f'<article class="card"><h3>{_METRICS[key]}</h3>'
                     f'<div class="value">{value}</div>{note}</article>')
    return f'<div class="cards">{"".join(cards)}</div>'


def _latency_chart(baseline: Sequence[Trace], candidate: Sequence[Trace] | None) -> str:
    series = [("Baseline", [t.total_latency_ms for t in baseline])]
    if candidate is not None:
        series.append(("Candidate", [t.total_latency_ms for t in candidate]))
    upper = max(1.0, max(max(values) for _, values in series))
    bins = 6
    counts: list[list[int]] = []
    for _, values in series:
        group = [0] * bins
        for value in values:
            group[min(bins - 1, int(value / upper * bins))] += 1
        counts.append(group)
    peak = max(max(group) for group in counts)
    description = ". ".join(
        f"{label} counts from fastest to slowest bin: {', '.join(map(str, group))}"
        for (label, _), group in zip(series, counts)
    )
    parts = [
        '<figure><figcaption>End-to-end latency (ms) · trace count per bin</figcaption>',
        '<svg viewBox="0 0 660 168" role="img" aria-labelledby="chart-title chart-desc">',
        '<title id="chart-title">Latency distribution</title>',
        f'<desc id="chart-desc">{description}.</desc>',
    ]
    for y, label in ((25, peak), (130, 0)):
        parts.append(f'<line class="axis" x1="40" x2="628" y1="{y}" y2="{y}"/>'
                     f'<text text-anchor="end" x="32" y="{y + 4}">{label}</text>')
    for i in range(bins + 1):
        x = 40 + 98 * i
        edge = upper * (i / bins)
        parts.append(f'<text text-anchor="middle" x="{x}" y="153">{edge:.4g}</text>')
        if i == bins:
            break
        bar_width = 34 if candidate is not None else 62
        for j, (label, _) in enumerate(series):
            count = counts[j][i]
            height = 105 * count / peak
            parts.append(f'<rect class="{label.lower()}" x="{x + 12 + j * 38}" y="{130 - height:.2f}" '
                         f'width="{bar_width}" height="{height:.2f}">'
                         f'<title>{label}: {count} traces in bin {i + 1}</title></rect>')
    parts.append('</svg><div class="legend"><span>Baseline</span>')
    if candidate is not None:
        parts.append('<span class="second">Candidate</span>')
    parts.append('</div></figure>')
    return "".join(parts)


def _metrics_table(summary: RunSummary, diff: DiffResult | None) -> str:
    headings = ["Metric", "Baseline"]
    if diff is not None:
        headings.extend(["Candidate", "Change"])
    rows: list[str] = []
    for key, label in _METRICS.items():
        cells = f"<td>{label}</td><td>{_fmt(key, summary.metrics[key])}</td>"
        if diff is not None:
            cells += f"<td>{_fmt(key, diff.candidate.metrics[key])}</td><td>{_delta(diff, key)}</td>"
        rows.append(f"<tr>{cells}</tr>")
    return "<details><summary>All metrics</summary>" + _table(headings, rows) + "</details>"


def _case_results(summary: RunSummary, traces: Sequence[Trace]) -> dict[str, CaseResult]:
    if summary.suite_result is not None:
        return {case.trace_id: case for case in summary.suite_result.cases}
    return {t.trace_id: CaseResult(t.trace_id, [
        AssertionResult("expected_outcome", summary.passes[t.trace_id], "success", t.outcome)
    ], []) for t in traces}


def _assertions(runs: list[tuple[str, dict[str, CaseResult]]]) -> str:
    ids = dict.fromkeys(key for _, cases in runs for key in cases)
    parts: list[str] = []
    for key in ids:
        cases = [(label, results[key]) for label, results in runs if key in results]
        failed = any(not case.passed for _, case in cases)
        status = " · ".join(f"{label} {_badge(case.passed)}" for label, case in cases)
        parts.append(f'<details{" open" if failed else ""}><summary>{escape(key)}'
                     f'<span class="note">{status}</span></summary>')
        for label, case in cases:
            if len(runs) > 1:
                parts.append(f"<h3>{label}</h3>")
            rows = (f'<tr><td><code>{escape(a.rule)}</code></td><td>{_code(a.expected)}</td>'
                    f'<td>{_code(a.actual)}</td><td>{_badge(a.passed)}</td></tr>' for a in case.assertions)
            parts.append(_table(["Rule", "Expected", "Observed", "Result"], rows, "wide"))
        parts.append("</details>")
    return "".join(parts)


def _tool(call: ToolCall | None) -> str:
    return f'<code>{escape(call.name)}</code>{_code(call.arguments)}' if call is not None else "—"


def _diff_row(call: CallDiff) -> str:
    op = escape(call.operation)
    paths = "".join(f'<div class="note">{escape(a.path)}</div>' for a in call.arguments)
    style = "" if call.operation == "equal" else ' class="changed"'
    return (f'<tr{style}><td><span class="op">{op}</span>{paths}</td>'
            f'<td>{_tool(call.baseline)}</td><td>{_tool(call.candidate)}</td></tr>')


def _divergences(diff: DiffResult) -> str:
    parts: list[str] = []
    for trace in diff.traces:
        if trace.diverged:
            table = _table(["Edit", "Baseline call", "Candidate call"],
                           (_diff_row(c) for c in trace.calls), "side wide")
            parts.append(f'<details open><summary>{escape(trace.trace_id)}'
                         f'<span class="note">{trace.status}</span></summary>{table}</details>')
    return "".join(parts) or "<p>All tool names and arguments match.</p>"


def _event_row(event: ReplayEvent) -> str:
    response = event.response
    value = "—" if response is None else _code(response.output if response.error is None else {"error": response.error})
    return f"<tr><td>{_tool(event.call)}</td><td>{value}</td><td>{event.source}</td></tr>"


def _single_tools(traces: Sequence[Trace], summary: RunSummary) -> str:
    cases = _case_results(summary, traces) if summary.suite_result else {}
    parts: list[str] = []
    for trace in traces:
        case = cases.get(trace.trace_id)
        events = case.replay if case else replay_trace(trace)
        table = _table(["Tool call", "Response", "Source"], (_event_row(e) for e in events), "wide")
        parts.append(f'<details><summary>{escape(trace.trace_id)}<span class="note">{len(events)} calls</span>'
                     f'</summary>{table}</details>')
    return "".join(parts)


def generate_report(
    baseline_traces: Iterable[Trace], candidate_traces: Iterable[Trace] | None = None,
    suite: Suite | None = None,
) -> str:
    """Render one run or a paired comparison as a deterministic, offline HTML file."""
    before = list(baseline_traces)
    after = list(candidate_traces) if candidate_traces is not None else None
    diff = compare_runs(before, after, suite) if after is not None else None
    baseline = diff.baseline if diff else summarize_run(before, suite)
    latest = diff.candidate if diff else baseline
    title = "Run comparison" if diff else "Run report"
    subtitle = f"{len(before)} baseline traces"
    runs = [("Baseline", _case_results(baseline, before))]
    gate = ""
    if diff is not None and after is not None:
        subtitle += f" · {len(after)} candidate traces"
        runs.append(("Candidate", _case_results(latest, after)))
        reasons = "".join(f"<li>{escape(r)}</li>" for r in diff.regressions)
        gate = (f'<div class="gate{" failed" if reasons else ""}"><b>Regression gate</b> {_badge(diff.passed)}'
                + (f"<ul>{reasons}</ul>" if reasons else "") + "</div>")
    subtitle += f" · {escape(suite.name)}" if suite else " · Recorded outcomes"
    tool_title = "Tool-call divergence" if diff else "Tool calls"
    tools = _divergences(diff) if diff else _single_tools(before, baseline)
    return f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<meta http-equiv="Content-Security-Policy" content="default-src 'none'; style-src 'unsafe-inline'">
<title>{title} | tracebench</title><style>{_STYLE}</style></head><body>
<div class="top"><span class="brand">tracebench</span><nav aria-label="Report sections">
<a href="#summary">Summary</a><a href="#assertions">Assertions</a><a href="#tools">Tool calls</a></nav></div>
<main><header><h1>{title}</h1><p class="sub">{subtitle}</p></header>
<section id="summary"><h2>{"Candidate summary" if diff else "Summary"}</h2>{_cards(latest, diff)}{gate}
{_latency_chart(before, after)}{_metrics_table(baseline, diff)}</section>
<section id="assertions"><h2>Assertions</h2>{_assertions(runs)}</section>
<section id="tools"><h2>{tool_title}</h2>{tools}</section></main></body></html>
"""
