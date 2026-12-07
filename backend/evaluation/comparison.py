"""Comparison of benchmark runs: metric deltas and markdown tables."""

from __future__ import annotations

import json
from collections.abc import Iterable, Sequence
from pathlib import Path
from typing import Any

from backend.evaluation.config import BenchmarkConfig
from backend.evaluation.run_evaluation import REPORTS_DIR, RUNS_DIR, run_benchmark

METRIC_PATHS: list[tuple[str, tuple[str, ...], str]] = [
    ("retrieval.hybrid.precision_at_k", ("retrieval", "strategies", "hybrid", "precision_at_k"), "gte"),
    ("retrieval.hybrid.recall_at_k", ("retrieval", "strategies", "hybrid", "recall_at_k"), "gte"),
    ("retrieval.hybrid.f1_at_k", ("retrieval", "strategies", "hybrid", "f1_at_k"), "gte"),
    ("retrieval.hybrid.mrr", ("retrieval", "strategies", "hybrid", "mrr"), "gte"),
    ("retrieval.hybrid.ndcg_at_k", ("retrieval", "strategies", "hybrid", "ndcg_at_k"), "gte"),
    ("retrieval.keyword.ndcg_at_k", ("retrieval", "strategies", "keyword", "ndcg_at_k"), "gte"),
    ("retrieval.semantic.ndcg_at_k", ("retrieval", "strategies", "semantic", "ndcg_at_k"), "gte"),
    ("retrieval.reranked.ndcg_at_k", ("retrieval", "reranked", "ndcg_at_k"), "gte"),
    ("retrieval.reranked.mrr", ("retrieval", "reranked", "mrr"), "gte"),
    ("nlp.classification.macro_f1", ("nlp", "classification", "macro_f1"), "gte"),
    ("nlp.similarity.spearman", ("nlp", "similarity", "spearman_correlation"), "gte"),
    ("nlp.similarity.pearson", ("nlp", "similarity", "pearson_correlation"), "gte"),
    ("nlp.clustering.ari", ("nlp", "clustering", "adjusted_rand_index"), "gte"),
    ("nlp.clustering.nmi", ("nlp", "clustering", "normalized_mutual_info"), "gte"),
    ("nlp.clustering.silhouette", ("nlp", "clustering", "silhouette_score"), "gte"),
    ("nlp.clustering.noise_ratio", ("nlp", "clustering", "noise_ratio"), "lte"),
    ("nlp.duplicates.pair_precision", ("nlp", "duplicates", "pair_precision"), "gte"),
    ("nlp.duplicates.pair_recall", ("nlp", "duplicates", "pair_recall"), "gte"),
    ("nlp.duplicates.pair_f1", ("nlp", "duplicates", "pair_f1"), "gte"),
    ("nlp.duplicates.relation_accuracy", ("nlp", "duplicates", "relation_accuracy"), "gte"),
    ("rag.faithfulness", ("rag", "faithfulness"), "gte"),
    ("rag.answer_relevancy", ("rag", "answer_relevancy"), "gte"),
    ("rag.context_precision", ("rag", "context_precision"), "gte"),
    ("rag.context_recall", ("rag", "context_recall"), "gte"),
    ("rag.citation_accuracy", ("rag", "citation_accuracy"), "gte"),
    ("rag.hallucination_rate", ("rag", "hallucination_rate"), "lte"),
    ("rag.citations.citation_precision", ("rag", "citations", "citation_precision"), "gte"),
    ("rag.citations.citation_recall", ("rag", "citations", "citation_recall"), "gte"),
    ("rag.abstention.abstention_accuracy", ("rag", "abstention", "abstention_accuracy"), "gte"),
    ("rag.abstention.false_answer_rate", ("rag", "abstention", "false_answer_rate"), "lte"),
    ("system.p50_latency_ms", ("system", "p50_latency_ms"), "lte"),
    ("system.p95_latency_ms", ("system", "p95_latency_ms"), "lte"),
    ("system.p99_latency_ms", ("system", "p99_latency_ms"), "lte"),
    ("system.throughput_rps", ("system", "throughput_rps"), "gte"),
    ("system.indexing_docs_per_min", ("system", "indexing_throughput_docs_per_min"), "gte"),
]


def _get(report: dict[str, Any], path: Sequence[str]) -> float | None:
    current: Any = report
    for key in path:
        if not isinstance(current, dict) or key not in current:
            return None
        current = current[key]
    if isinstance(current, bool) or not isinstance(current, (int, float)):
        return None
    return float(current)


def compare_reports(
    baseline: dict[str, Any],
    candidate: dict[str, Any],
    metrics: Iterable[tuple[str, tuple[str, ...], str]] | None = None,
) -> list[dict[str, Any]]:
    """Return one row per metric with baseline, candidate and delta values."""
    rows: list[dict[str, Any]] = []
    for name, path, direction in metrics or METRIC_PATHS:
        base_value = _get(baseline, path)
        cand_value = _get(candidate, path)
        delta = None
        delta_pct = None
        if base_value is not None and cand_value is not None:
            delta = round(cand_value - base_value, 6)
            if base_value != 0:
                delta_pct = round((cand_value - base_value) / abs(base_value) * 100.0, 2)
        rows.append(
            {
                "metric": name,
                "direction": direction,
                "baseline": base_value,
                "candidate": cand_value,
                "delta": delta,
                "delta_pct": delta_pct,
            }
        )
    return rows


def format_markdown_table(rows: list[dict[str, Any]]) -> str:
    """Render comparison rows as a markdown table."""
    header = (
        "| Metric | Direction | Baseline | Candidate | Delta | Delta % | Verdict |\n"
        "|---|---|---|---|---|---|---|\n"
    )
    lines = []
    for row in rows:
        if row["baseline"] is None or row["candidate"] is None:
            verdict = "n/a"
        elif row["direction"] == "gte":
            verdict = "improved" if row["delta"] > 0 else ("same" if row["delta"] == 0 else "worse")
        else:
            verdict = "improved" if row["delta"] < 0 else ("same" if row["delta"] == 0 else "worse")
        base = "n/a" if row["baseline"] is None else f"{row['baseline']:.4f}"
        cand = "n/a" if row["candidate"] is None else f"{row['candidate']:.4f}"
        delta = "n/a" if row["delta"] is None else f"{row['delta']:+.4f}"
        pct = "n/a" if row["delta_pct"] is None else f"{row['delta_pct']:+.2f}%"
        lines.append(
            f"| {row['metric']} | {row['direction']} | {base} | {cand} | {delta} | {pct} | {verdict} |"
        )
    return header + "\n".join(lines)


def run_matrix(configs: Sequence[BenchmarkConfig], repeat: int = 1) -> list[dict[str, Any]]:
    """Run a list of configurations and return their reports in order."""
    reports: list[dict[str, Any]] = []
    for config in configs:
        reports.append(run_benchmark(config=config, repeat=repeat, save_report=True))
    return reports


def load_report(label: str) -> dict[str, Any]:
    """Load a saved run report by label."""
    path = RUNS_DIR / f"{label}.json"
    if not path.exists():
        raise FileNotFoundError(f"No saved benchmark run named '{label}' in {RUNS_DIR}")
    return json.loads(path.read_text(encoding="utf-8"))


def list_runs() -> list[dict[str, Any]]:
    """List saved benchmark runs with their headline metrics."""
    runs: list[dict[str, Any]] = []
    if not RUNS_DIR.exists():
        return runs
    for path in sorted(RUNS_DIR.glob("*.json")):
        report = json.loads(path.read_text(encoding="utf-8"))
        runs.append(
            {
                "label": report.get("label", path.stem),
                "timestamp": report.get("timestamp"),
                "config": report.get("config", {}),
                "metrics": {
                    "hybrid_ndcg": _get(report, ("retrieval", "strategies", "hybrid", "ndcg_at_k")),
                    "hybrid_mrr": _get(report, ("retrieval", "strategies", "hybrid", "mrr")),
                    "macro_f1": _get(report, ("nlp", "classification", "macro_f1")),
                    "duplicate_f1": _get(report, ("nlp", "duplicates", "pair_f1")),
                    "faithfulness": _get(report, ("rag", "faithfulness")),
                    "citation_precision": _get(report, ("rag", "citations", "citation_precision")),
                    "abstention_accuracy": _get(report, ("rag", "abstention", "abstention_accuracy")),
                    "p95_latency_ms": _get(report, ("system", "p95_latency_ms")),
                },
            }
        )
    return runs


def history() -> list[dict[str, Any]]:
    """Read the append-only benchmark history."""
    path = REPORTS_DIR / "history.jsonl"
    if not path.exists():
        return []
    rows = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            rows.append(json.loads(line))
    return rows


def reports_dir() -> Path:
    """Return the directory holding benchmark reports."""
    return REPORTS_DIR
