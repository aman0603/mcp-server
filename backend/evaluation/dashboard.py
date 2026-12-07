"""Evaluation dashboard: current results, history, quality, reliability and failures."""

from __future__ import annotations

import html
import json
from pathlib import Path
from typing import Any

from backend.evaluation.comparison import history, list_runs
from backend.evaluation.run_evaluation import REPORTS_DIR, RUNS_DIR

PYTEST_REPORT_PATH = REPORTS_DIR / "pytest_report.json"


def _load_json(path: Path) -> dict[str, Any] | None:
    if not path.exists():
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError:
        return None


def load_pytest_report() -> dict[str, Any]:
    """Load the pytest summary produced by ``scripts/run_tests.py``."""
    return _load_json(PYTEST_REPORT_PATH) or {
        "available": False,
        "summary": {},
        "failures": [],
        "categories": {},
    }


def build_dashboard_data() -> dict[str, Any]:
    """Assemble every section shown by the dashboard."""
    latest = _load_json(REPORTS_DIR / "latest.json")
    runs = list_runs()
    trend = history()
    pytest_report = load_pytest_report()

    retrieval = {}
    nlp = {}
    rag = {}
    system = {}
    config = {}
    regressions: list[dict[str, Any]] = []

    if latest:
        retrieval = latest.get("retrieval", {})
        nlp = latest.get("nlp", {})
        rag = latest.get("rag", {})
        system = latest.get("system", {})
        config = latest.get("config", {})
        regressions = latest.get("regressions", [])

    return {
        "generated_at": latest.get("timestamp") if latest else None,
        "has_benchmark": latest is not None,
        "config": config,
        "retrieval": retrieval,
        "nlp": nlp,
        "rag": rag,
        "system": system,
        "mcp": {
            "tool_success_rate": system.get("tool_success_rate"),
            "error_rate": system.get("error_rate"),
            "timeout_rate": system.get("timeout_rate"),
            "edge_cases_passed": system.get("edge_cases_passed"),
            "edge_cases_total": system.get("edge_cases_total"),
            "failures": system.get("failures", []),
        },
        "api_latency": {
            "p50_latency_ms": system.get("p50_latency_ms"),
            "p95_latency_ms": system.get("p95_latency_ms"),
            "p99_latency_ms": system.get("p99_latency_ms"),
            "throughput_rps": system.get("throughput_rps"),
            "indexing_docs_per_min": system.get("indexing_throughput_docs_per_min"),
        },
        "history": runs,
        "trend": trend,
        "regressions": regressions,
        "tests": pytest_report,
    }


def _fmt(value: Any, digits: int = 4) -> str:
    if value is None:
        return "n/a"
    if isinstance(value, float):
        return f"{value:.{digits}f}"
    return html.escape(str(value))


def _metric_rows(metrics: dict[str, Any], keys: list[tuple[str, str]]) -> str:
    rows = []
    for label, key in keys:
        rows.append(
            f"<tr><th>{html.escape(label)}</th><td>{_fmt(metrics.get(key))}</td></tr>"
        )
    return "\n".join(rows)


def render_html(data: dict[str, Any] | None = None) -> str:
    """Render the dashboard as a self-contained HTML document."""
    data = data or build_dashboard_data()
    retrieval = data.get("retrieval", {})
    strategies = retrieval.get("strategies", {})
    nlp = data.get("nlp", {})
    rag = data.get("rag", {})
    system = data.get("system", {})
    tests = data.get("tests", {})
    test_summary = tests.get("summary", {})

    strategy_rows = []
    for name, summary in strategies.items():
        strategy_rows.append(
            "<tr>"
            f"<td>{html.escape(name)}</td>"
            f"<td>{_fmt(summary.get('precision_at_k'))}</td>"
            f"<td>{_fmt(summary.get('recall_at_k'))}</td>"
            f"<td>{_fmt(summary.get('f1_at_k'))}</td>"
            f"<td>{_fmt(summary.get('mrr'))}</td>"
            f"<td>{_fmt(summary.get('ndcg_at_k'))}</td>"
            f"<td>{_fmt(summary.get('hit_rate_at_k'))}</td>"
            "</tr>"
        )

    history_rows = []
    for run in data.get("history", []):
        metrics = run.get("metrics", {})
        history_rows.append(
            "<tr>"
            f"<td>{html.escape(str(run.get('label')))}</td>"
            f"<td>{_fmt(metrics.get('hybrid_ndcg'))}</td>"
            f"<td>{_fmt(metrics.get('macro_f1'))}</td>"
            f"<td>{_fmt(metrics.get('duplicate_f1'))}</td>"
            f"<td>{_fmt(metrics.get('faithfulness'))}</td>"
            f"<td>{_fmt(metrics.get('citation_precision'))}</td>"
            f"<td>{_fmt(metrics.get('abstention_accuracy'))}</td>"
            f"<td>{_fmt(metrics.get('p95_latency_ms'), 2)}</td>"
            "</tr>"
        )

    failure_rows = []
    for failure in tests.get("failures", [])[:50]:
        failure_rows.append(
            "<tr>"
            f"<td>{html.escape(str(failure.get('nodeid', '')))}</td>"
            f"<td>{html.escape(str(failure.get('outcome', '')))}</td>"
            f"<td>{html.escape(str(failure.get('message', ''))[:300])}</td>"
            "</tr>"
        )

    regression_rows = []
    for regression in data.get("regressions", []):
        regression_rows.append(
            "<tr>"
            f"<td>{html.escape(regression.get('metric', ''))}</td>"
            f"<td>{_fmt(regression.get('previous'))}</td>"
            f"<td>{_fmt(regression.get('current'))}</td>"
            f"<td>{_fmt(regression.get('delta'))}</td>"
            "</tr>"
        )

    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<title>Enterprise Knowledge Server — Evaluation Dashboard</title>
<style>
  :root {{ color-scheme: light dark; }}
  body {{ font-family: ui-sans-serif, system-ui, sans-serif; margin: 0; padding: 2rem;
          background: #0f1115; color: #e6e6e6; }}
  h1 {{ margin-bottom: .25rem; }}
  h2 {{ margin-top: 2rem; border-bottom: 1px solid #2a2f3a; padding-bottom: .35rem; }}
  .grid {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(220px, 1fr)); gap: 1rem; }}
  .card {{ background: #171a21; border: 1px solid #2a2f3a; border-radius: 10px; padding: 1rem; }}
  .card .value {{ font-size: 1.6rem; font-weight: 600; }}
  .card .label {{ color: #9aa4b2; font-size: .85rem; text-transform: uppercase; letter-spacing: .04em; }}
  table {{ width: 100%; border-collapse: collapse; margin-top: .75rem; }}
  th, td {{ text-align: left; padding: .45rem .6rem; border-bottom: 1px solid #232833; font-size: .92rem; }}
  thead th {{ color: #9aa4b2; font-weight: 600; text-transform: uppercase; font-size: .75rem; }}
  .meta {{ color: #9aa4b2; font-size: .9rem; }}
  .pill {{ display: inline-block; padding: .1rem .5rem; border-radius: 999px; font-size: .78rem;
           background: #223047; color: #9ecbff; }}
  .fail {{ color: #ff8f8f; }}
  .ok {{ color: #7ee787; }}
</style>
</head>
<body>
<h1>Enterprise Knowledge Server — Evaluation Dashboard</h1>
<p class="meta">Benchmark generated: {_fmt(data.get('generated_at'))} ·
   dataset version: {_fmt(data.get('config', {}).get('dataset_version'))} ·
   embedding: {_fmt(data.get('config', {}).get('embedding_model'))} ·
   chunking: {_fmt(data.get('config', {}).get('chunk_size'))}/{_fmt(data.get('config', {}).get('chunk_overlap'))}</p>

<h2>Current benchmark</h2>
<div class="grid">
  <div class="card"><div class="label">Hybrid NDCG@K</div>
    <div class="value">{_fmt(strategies.get('hybrid', {}).get('ndcg_at_k'))}</div></div>
  <div class="card"><div class="label">Hybrid Recall@K</div>
    <div class="value">{_fmt(strategies.get('hybrid', {}).get('recall_at_k'))}</div></div>
  <div class="card"><div class="label">Classification macro F1</div>
    <div class="value">{_fmt(nlp.get('classification', {}).get('macro_f1'))}</div></div>
  <div class="card"><div class="label">Duplicate pair F1</div>
    <div class="value">{_fmt(nlp.get('duplicates', {}).get('pair_f1'))}</div></div>
  <div class="card"><div class="label">RAG faithfulness</div>
    <div class="value">{_fmt(rag.get('faithfulness'))}</div></div>
  <div class="card"><div class="label">Citation precision</div>
    <div class="value">{_fmt(rag.get('citations', {}).get('citation_precision'))}</div></div>
  <div class="card"><div class="label">Abstention accuracy</div>
    <div class="value">{_fmt(rag.get('abstention', {}).get('abstention_accuracy'))}</div></div>
  <div class="card"><div class="label">p95 latency (ms)</div>
    <div class="value">{_fmt(system.get('p95_latency_ms'), 2)}</div></div>
</div>

<h2>Retrieval quality by strategy</h2>
<table><thead><tr><th>Strategy</th><th>Precision@K</th><th>Recall@K</th><th>F1@K</th>
<th>MRR</th><th>NDCG@K</th><th>Hit rate</th></tr></thead>
<tbody>{''.join(strategy_rows) or '<tr><td colspan="7">No benchmark run yet</td></tr>'}</tbody></table>

<h2>NLP performance</h2>
<table><tbody>
{_metric_rows(nlp.get('classification', {}), [('Accuracy', 'accuracy'), ('Macro precision', 'macro_precision'), ('Macro recall', 'macro_recall'), ('Macro F1', 'macro_f1')])}
{_metric_rows(nlp.get('similarity', {}), [('Spearman', 'spearman_correlation'), ('Pearson', 'pearson_correlation'), ('NDCG@K', 'ndcg_at_k')])}
{_metric_rows(nlp.get('clustering', {}), [('ARI', 'adjusted_rand_index'), ('NMI', 'normalized_mutual_info'), ('Silhouette', 'silhouette_score'), ('Noise ratio', 'noise_ratio')])}
{_metric_rows(nlp.get('duplicates', {}), [('Pair precision', 'pair_precision'), ('Pair recall', 'pair_recall'), ('Pair F1', 'pair_f1'), ('Relation accuracy', 'relation_accuracy')])}
</tbody></table>

<h2>RAG quality</h2>
<table><tbody>
{_metric_rows(rag, [('Faithfulness', 'faithfulness'), ('Answer relevancy', 'answer_relevancy'), ('Context precision', 'context_precision'), ('Context recall', 'context_recall'), ('Citation accuracy', 'citation_accuracy'), ('Hallucination rate', 'hallucination_rate')])}
{_metric_rows(rag.get('citations', {}), [('Citation precision', 'citation_precision'), ('Citation recall', 'citation_recall'), ('Claim support rate', 'claim_support_rate'), ('Unsupported claim rate', 'unsupported_claim_rate')])}
{_metric_rows(rag.get('abstention', {}), [('Abstention accuracy', 'abstention_accuracy'), ('False abstention rate', 'false_abstention_rate'), ('False answer rate', 'false_answer_rate')])}
</tbody></table>

<h2>MCP tool reliability & API latency</h2>
<table><tbody>
{_metric_rows(data.get('mcp', {}), [('Tool success rate', 'tool_success_rate'), ('Error rate', 'error_rate'), ('Timeout rate', 'timeout_rate'), ('Edge cases passed', 'edge_cases_passed'), ('Edge cases total', 'edge_cases_total')])}
{_metric_rows(data.get('api_latency', {}), [('p50 latency (ms)', 'p50_latency_ms'), ('p95 latency (ms)', 'p95_latency_ms'), ('p99 latency (ms)', 'p99_latency_ms'), ('Throughput (rps)', 'throughput_rps'), ('Indexing docs/min', 'indexing_docs_per_min')])}
</tbody></table>

<h2>Historical benchmark comparison</h2>
<table><thead><tr><th>Run</th><th>Hybrid NDCG</th><th>Macro F1</th><th>Duplicate F1</th>
<th>Faithfulness</th><th>Citation precision</th><th>Abstention acc.</th><th>p95 ms</th></tr></thead>
<tbody>{''.join(history_rows) or '<tr><td colspan="8">No runs recorded</td></tr>'}</tbody></table>

<h2>Regressions vs previous run</h2>
<table><thead><tr><th>Metric</th><th>Previous</th><th>Current</th><th>Delta</th></tr></thead>
<tbody>{''.join(regression_rows) or '<tr><td colspan="4" class="ok">No regressions detected</td></tr>'}</tbody></table>

<h2>Test suite</h2>
<p class="meta">
  <span class="pill">total {_fmt(test_summary.get('total', 'n/a'))}</span>
  <span class="pill">passed {_fmt(test_summary.get('passed', 'n/a'))}</span>
  <span class="pill">failed {_fmt(test_summary.get('failed', 'n/a'))}</span>
  <span class="pill">skipped {_fmt(test_summary.get('skipped', 'n/a'))}</span>
  <span class="pill">errors {_fmt(test_summary.get('errors', 'n/a'))}</span>
</p>
<table><thead><tr><th>Test</th><th>Outcome</th><th>Message</th></tr></thead>
<tbody>{''.join(failure_rows) or '<tr><td colspan="3" class="ok">No failed test cases recorded</td></tr>'}</tbody></table>
</body>
</html>
"""


def write_dashboard(output_path: Path) -> Path:
    """Write the dashboard HTML to disk and return the path."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(render_html(), encoding="utf-8")
    return output_path


def runs_directory() -> Path:
    """Return the directory holding individual benchmark runs."""
    return RUNS_DIR
