"""Retrieval evaluator comparing BM25, semantic vector, and hybrid RRF search."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field

from sqlalchemy.orm import Session

from backend.evaluation.metrics.retrieval import evaluate_retrieval_query
from backend.retrieval.hybrid import HybridRetriever


@dataclass
class RetrievalCase:
    """Ground-truth retrieval evaluation case."""

    query: str
    expected_doc_ids: list[str]
    relevance_grades: Mapping[str, float] | None = None


@dataclass
class StrategySummary:
    """Aggregated retrieval metrics for a single search mode."""

    mode: str
    k: int
    num_cases: int
    precision_at_k: float
    recall_at_k: float
    f1_at_k: float
    mrr: float
    ndcg_at_k: float
    hit_rate_at_k: float
    failed_queries: list[str] = field(default_factory=list)


@dataclass
class StrategyComparisonReport:
    """Side-by-side comparison of keyword (BM25), semantic (vector), and hybrid search."""

    k: int
    strategies: dict[str, StrategySummary]


def evaluate_retrieval_strategies(
    db: Session,
    retriever: HybridRetriever,
    cases: list[RetrievalCase],
    k: int = 5,
    modes: tuple[str, ...] = ("keyword", "semantic", "hybrid"),
) -> StrategyComparisonReport:
    """Evaluate BM25, vector, and hybrid search separately on the same dataset."""
    strategies: dict[str, StrategySummary] = {}

    for mode in modes:
        if not cases:
            strategies[mode] = StrategySummary(
                mode=mode,
                k=k,
                num_cases=0,
                precision_at_k=0.0,
                recall_at_k=0.0,
                f1_at_k=0.0,
                mrr=0.0,
                ndcg_at_k=0.0,
                hit_rate_at_k=0.0,
            )
            continue

        metrics_list: list[dict[str, float]] = []
        failed: list[str] = []

        for case in cases:
            hits = retriever.search(db=db, query=case.query, top_k=k * 2, mode=mode)
            seen: set[str] = set()
            doc_ids: list[str] = []
            for h in hits:
                if h.document_id not in seen:
                    seen.add(h.document_id)
                    doc_ids.append(h.document_id)

            res = evaluate_retrieval_query(
                retrieved_doc_ids=doc_ids,
                relevant_doc_ids=case.expected_doc_ids,
                k=k,
                relevance_grades=case.relevance_grades,
            )
            metrics_list.append(res)
            if res["hit_rate_at_k"] == 0.0:
                failed.append(case.query)

        n = len(metrics_list)
        strategies[mode] = StrategySummary(
            mode=mode,
            k=k,
            num_cases=n,
            precision_at_k=round(sum(m["precision_at_k"] for m in metrics_list) / n, 4),
            recall_at_k=round(sum(m["recall_at_k"] for m in metrics_list) / n, 4),
            f1_at_k=round(sum(m["f1_at_k"] for m in metrics_list) / n, 4),
            mrr=round(sum(m["reciprocal_rank"] for m in metrics_list) / n, 4),
            ndcg_at_k=round(sum(m["ndcg_at_k"] for m in metrics_list) / n, 4),
            hit_rate_at_k=round(sum(m["hit_rate_at_k"] for m in metrics_list) / n, 4),
            failed_queries=failed,
        )

    return StrategyComparisonReport(k=k, strategies=strategies)
