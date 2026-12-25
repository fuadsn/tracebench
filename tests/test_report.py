from __future__ import annotations

import json
import subprocess
import sys
from copy import deepcopy
from html.parser import HTMLParser
from pathlib import Path

from tracebench import Trace, dump_traces
from tracebench.cli import main
from tracebench.report import generate_report
from tracebench.suite import parse_suite

EXAMPLES = Path(__file__).resolve().parents[1] / "examples"


class ReportParser(HTMLParser):
    def __init__(self) -> None:
        super().__init__()
        self.tags: list[str] = []
        self.references: list[str] = []
        self.ids: list[str] = []

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        self.tags.append(tag)
        for key, value in attrs:
            if key in ("src", "href", "action", "srcset") and value:
                self.references.append(value)
            if key == "id" and value:
                self.ids.append(value)


def test_offline_single_run_with_recorded_replies(sample: Trace) -> None:
    html = generate_report([sample])
    parser = ReportParser()
    parser.feed(html)
    assert html.startswith("<!doctype html>") and "<title>Run report" in html
    assert "http://" not in html and "https://" not in html and "@import" not in html
    assert all(ref.startswith("#") and ref[1:] in parser.ids for ref in parser.references)
    assert {"svg", "rect", "table", "style", "figcaption"} <= set(parser.tags)
    assert {"link", "script", "iframe"}.isdisjoint(parser.tags)
    assert "prefers-color-scheme:dark" in html
    assert "search_code" in html and "def parse(s)" in html and "recorded" in html
    assert "expected_outcome" in html and "PASS" in html
    assert html == generate_report([sample])


def test_comparison_charts_and_failed_assertions(sample: Trace) -> None:
    candidate = deepcopy(sample)
    candidate.steps[0].tool_calls[0].arguments["limit"] = 100
    candidate.final_output = None
    suite = parse_suite({"cases": {"lookup": {"final_output": {"contains": "Parser found"}}}})
    html = generate_report([sample], [candidate], suite)
    assert all(s in html for s in ("Run comparison", "Candidate summary", "Tool-call divergence",
                                    "final_output.contains", "new failures (1 &gt; 0): lookup",
                                    "Baseline call", "Candidate call", "/limit", ">FAIL<"))
    parser = ReportParser()
    parser.feed(html)
    assert parser.tags.count("rect") == 12
    assert "All tool names and arguments match." in generate_report([sample], [deepcopy(sample)])
    sample.steps.clear()
    assert "<svg" in generate_report([sample], [sample])


def test_trace_suite_and_diagnostics_are_escaped(sample: Trace) -> None:
    payload = '<script>alert("trace")</script>'
    sample.trace_id = payload
    sample.steps[0].tool_calls[0].arguments["query"] = "<img src=x>"
    sample.final_output = payload
    suite = parse_suite({"name": payload, "cases": {payload: {"final_output": {"contains": "clean"}}}})
    html = generate_report([sample], suite=suite)
    parser = ReportParser()
    parser.feed(html)
    assert "script" not in parser.tags and "img" not in parser.tags
    assert "&lt;script&gt;" in html and "&lt;img src=x&gt;" in html


def test_examples_end_to_end(tmp_path: Path) -> None:
    def cli(*args: str | Path) -> subprocess.CompletedProcess[str]:
        return subprocess.run([sys.executable, "-m", "tracebench", *(str(a) for a in args)],
                              text=True, capture_output=True, cwd=tmp_path, check=False)

    before, after, suite = (EXAMPLES / name for name in ("baseline.jsonl", "candidate.jsonl", "suite.yaml"))
    for path in (before, after):
        assert cli("validate", path).stdout.strip() == "Validated 7 traces."
    run = cli("run", before, "--suite", suite, "--json")
    assert run.returncode == 0 and json.loads(run.stdout)["passed_count"] == 7
    run = cli("run", after, "--suite", suite, "--json")
    assert run.returncode == 1 and json.loads(run.stdout)["passed_count"] == 6
    diff = cli("diff", before, after, "--suite", suite, "--max-latency-pct", "5", "--json")
    assert diff.returncode == 1
    data = json.loads(diff.stdout)
    assert data["new_failures"] == ["csv-quotes"]
    assert data["metrics"]["total_cost_usd"]["delta"] < 0
    assert data["metrics"]["latency_p50_ms"]["delta"] < 0
    assert data["metrics"]["latency_p95_ms"]["delta_pct"] > 5
    assert cli("diff", before, before, "--suite", suite, "--max-cost-pct", "0").returncode == 0
    for paths in ((before, after), (before,)):
        report = tmp_path / "comparison.html"
        result = cli("report", *paths, "--suite", suite, "--out", report)
        assert result.returncode == 0, result.stderr
        html = report.read_text(encoding="utf-8")
        assert all(s in html for s in ("Rowstore maintenance", "cache-ttl", "csv-quotes", "<svg", "</html>"))
        assert "http://" not in html and "https://" not in html


def test_report_protects_input_and_existing_output(sample: Trace, tmp_path: Path) -> None:
    source = tmp_path / "baseline.jsonl"
    dump_traces([sample], source)
    original = source.read_bytes()
    assert main(["report", str(source), "--out", str(source)]) == 2
    assert source.read_bytes() == original
    report = tmp_path / "existing.html"
    report.write_text("old", encoding="utf-8")
    assert main(["report", str(source), str(tmp_path / "missing"), "--out", str(report)]) == 2
    assert report.read_text(encoding="utf-8") == "old"
