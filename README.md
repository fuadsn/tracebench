# tracebench

Replay recorded tool calls offline and gate agent changes in CI. A run is a UTF-8 JSONL file with one trajectory per line. Give the same task a stable `trace_id` across runs so a slow call, changed argument, or missing case can be traced back to the task.

Requires Python 3.10 or later. The library and CLI use only the standard library.

## Quickstart

From the checkout, run the CLI with `uv run`. To install the console script in an existing Python environment, use `python -m pip install .`.

```console
$ uv run tracebench validate examples/baseline.jsonl
Validated 7 traces.

$ uv run tracebench run examples/baseline.jsonl --suite examples/suite.yaml
Rowstore maintenance: 7/7 cases passed
PASS  parser-empty
PASS  cache-ttl
PASS  cli-exit
PASS  csv-quotes
PASS  retry-window
PASS  date-bucket
PASS  docs-index
```

```sh
uv run tracebench diff examples/baseline.jsonl examples/candidate.jsonl \
  --suite examples/suite.yaml --max-latency-pct 5
```

The candidate cuts median latency from 1,966 to 1,769 ms. On `csv-quotes` it runs the targeted tests, then runs the whole I/O test directory. That trace takes 2,981 ms against a 2,700 ms budget. The diff exits 1 with these final lines.

```text
REGRESSION  new failures (1 > 0): csv-quotes
REGRESSION  p95 latency increased 14.39% (limit 5%)
gate: FAIL
```

```console
$ uv run tracebench report examples/baseline.jsonl examples/candidate.jsonl --suite examples/suite.yaml --out report.html
Wrote report.html
```

Open `report.html` locally. Omit the candidate path for a single-run report with recorded calls and replies. Both `run` and `diff` accept `--json` for machine-readable results.

## Architecture

| Stage | Contract |
| --- | --- |
| Schema and I/O | `load_traces` validates field names, types, step order and response links. Errors identify the physical JSONL line. `dump_traces` validates before replacing its destination. |
| Replay and assertions | `replay_trace` pairs calls with replies in call order. `run_suite` evaluates the recorded trajectory and returns a `SuiteResult` with expected and observed values for each assertion. |
| Comparison | `compare_runs` joins by trace ID, aligns call names with `difflib` and reports changed argument paths, aggregate deltas and regression reasons. |
| Report | `generate_report` renders the comparison or a single run as one HTML string with inline CSS and SVG. The comparison report uses the default gates. |

### Trace records

| Record | Fields |
| --- | --- |
| Trace | `trace_id`, `task`, `model`, `steps`, `outcome`, `final_output`, `metadata` |
| Step | `index`, `role`, `content`, `tool_calls`, `tool_responses`, `latency_ms`, `prompt_tokens`, `completion_tokens`, `cost_usd` |
| Tool call | `name`, `arguments` (object), optional `call_id` |
| Tool response | `call_id`, `name`, `output` (any JSON value), optional `error` and `latency_ms` |

Include every trace and step field. Use `null` for absent model, content or final text, `[]` for empty call lists and `{}` for empty metadata. Indices are nonnegative, strictly increasing integers. Token counts are nonnegative integers. Cost and latency are finite and nonnegative. Total latency sums step latency once, including any tool time already charged to a step.

A non-null call ID is unique within a trace. A response with a null ID consumes the oldest pending call of the same name. Unanswered calls appear as `missing` replay events. See the [paired example traces](examples/).

## Assertion suites

Use a `cases` mapping keyed by trace ID. Each case runs the shared `defaults` and its own assertions. A missing case fails. An empty rule set checks trace presence.

```yaml
name: Manifest check
defaults:
  expected_outcome: success
  forbidden_tools: [deploy]
  budgets: {max_tokens: 2500, max_cost_usd: 0.006}
cases:
  parser-empty:
    sequence: {mode: subsequence, tools: [edit_file, run_tests]}
    arguments:
      - tool: edit_file
        equals: {path: src/manifest.py}
        required_keys: [old, new]
        types: {new: string}
        regex: {new: 'line[.]strip'}
    final_output: {contains: "12 manifest tests passed"}
```

| Rule | Semantics |
| --- | --- |
| `sequence` | `exact` compares the entire list. `subsequence` requires calls in order, including repetitions. `required` checks set membership. |
| `arguments` | Each rule checks every call of its named tool and requires at least one match. `equals` compares the full JSON value of each listed key. `required_keys`, `types` and `regex` check presence, JSON type and string patterns. Types are `null`, `boolean`, `integer`, `number`, `string`, `array`, and `object`. |
| `forbidden_tools` | Fails if any listed name occurs. |
| `budgets` | Inclusive ceilings for `max_steps`, `max_latency_ms`, `max_tokens` and `max_cost_usd`. |
| `expected_outcome` | Exact match against the recorded outcome string. |
| `final_output` | Combine `contains`, `regex` and `fuzzy: {text: "expected answer", min_ratio: 0.9}`. Regex uses `re.search`. Fuzzy uses `SequenceMatcher` with `autojunk=False` and an inclusive ratio from 0 to 1. |
| `responses` | Check every replayed reply for a named tool against an `output` or `error` value. |

JSON uses the same keys. This suite injects a repeatable tool failure and checks the reply.

```json
{
  "mocks": {"run_tests": {"error": "worker offline"}},
  "cases": {"parser-empty": {"responses": {"run_tests": {"error": "worker offline"}}}}
}
```

Mocks supply tool replies. Replay reads subsequent calls, metrics, outcomes and final text from the recording. A call-specific mock takes precedence over a tool-wide reply.

```python
from tracebench import MockRegistry, MockReply, load_traces, replay_trace

trace = load_traces("examples/baseline.jsonl")[0]
registry = MockRegistry(by_call={("parser-empty", "parser-empty-4"): MockReply(error="worker offline")})
event = replay_trace(trace, registry)[-1]
assert event.response and event.response.error == "worker offline"
```

The YAML subset supports space-indented maps and lists, single-line inline collections, quoted and plain strings, JSON numbers, lowercase booleans, nulls and comments. Quote regex patterns and keys containing punctuation. The [example suite](examples/suite.yaml) exercises all three sequence modes.

## CI gates and metrics

- Latency percentiles use linear interpolation at rank `(n − 1) × p` over end-to-end trace latencies. Token and cost statistics include every supplied trace.
- With a suite, the pass rate uses its declared cases. With trace outcomes, it uses the fraction equal to `"success"`. `--max-pass-drop` is measured in percentage points.
- `--max-latency-pct` limits the p95 increase. `--max-cost-pct` limits the total cost increase. A rise from zero exceeds any finite percentage limit and has JSON `delta_pct: null`.
- Numeric latency, cost and pass-rate limits are opt-in. Missing baseline IDs in the candidate always fail the gate. `--max-new-failures` defaults to zero.
- Exit codes are `0` for success, `1` for a failed suite or regression, and `2` for input or usage errors. Generating a report succeeds even when it documents a failed gate.

## Tests

```sh
uv run --with pytest pytest -v
```
