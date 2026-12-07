"""Retrieval quality metrics: Precision@K, Recall@K, F1@K, MRR, NDCG@K, Hit Rate@K."""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence


def compute_precision_at_k(retrieved: Sequence[str], relevant: set[str], k: int) -> float:
    top_k = list(retrieved)[:k]
    if not top_k:
        return 0.0
    hits = sum(1 for doc_id in top_k if doc_id in relevant)
    return hits / len(top_k)


def compute_recall_at_k(retrieved: Sequence[str], relevant: set[str], k: int) -> float:
    if not relevant:
        return 0.0
    top_k = list(retrieved)[:k]
    hits = sum(1 for doc_id in top_k if doc_id in relevant)
    return hits / len(relevant)


def compute_f1_at_k(precision: float, recall: float) -> float:
    if precision + recall == 0:
        return 0.0
    return 2.0 * precision * recall / (precision + recall)


def compute_reciprocal_rank(retrieved: Sequence[str], relevant: set[str]) -> float:
    for rank, doc_id in enumerate(retrieved, start=1):
        if doc_id in relevant:
            return 1.0 / rank
    return 0.0


def compute_hit_rate_at_k(retrieved: Sequence[str], relevant: set[str], k: int) -> float:
    return 1.0 if any(doc_id in relevant for doc_id in list(retrieved)[:k]) else 0.0


def compute_ndcg_at_k(
    retrieved: Sequence[str],
    relevance_grades: Mapping[str, float],
    k: int,
) -> float:
    """Compute Normalized Discounted Cumulative Gain at K."""
    top_k = list(retrieved)[:k]
    if not top_k or not relevance_grades:
        return 0.0

    dcg = 0.0
    for idx, doc_id in enumerate(top_k, start=1):
        rel = float(relevance_grades.get(doc_id, 0.0))
        if rel > 0:
            dcg += (2.0**rel - 1.0) / math.log2(idx + 1)

    ideal_rels = sorted((float(v) for v in relevance_grades.values() if v > 0), reverse=True)[:k]
    idcg = sum((2.0**rel - 1.0) / math.log2(idx + 1) for idx, rel in enumerate(ideal_rels, start=1))
    if idcg == 0:
        return 0.0
    return dcg / idcg


def evaluate_retrieval_query(
    retrieved_doc_ids: Sequence[str],
    relevant_doc_ids: Sequence[str],
    k: int = 5,
    relevance_grades: Mapping[str, float] | None = None,
) -> dict[str, float]:
    """Compute all retrieval metrics for a single query."""
    relevant_set = set(relevant_doc_ids)
    grades = relevance_grades or {doc_id: 1.0 for doc_id in relevant_set}

    precision = compute_precision_at_k(retrieved_doc_ids, relevant_set, k)
    recall = compute_recall_at_k(retrieved_doc_ids, relevant_set, k)
    f1 = compute_f1_at_k(precision, recall)
    rr = compute_reciprocal_rank(retrieved_doc_ids, relevant_set)
    ndcg = compute_ndcg_at_k(retrieved_doc_ids, grades, k)
    hit_rate = compute_hit_rate_at_k(retrieved_doc_ids, relevant_set, k)

    return {
        "precision_at_k": round(precision, 4),
        "recall_at_k": round(recall, 4),
        "f1_at_k": round(f1, 4),
        "reciprocal_rank": round(rr, 4),
        "ndcg_at_k": round(ndcg, 4),
        "hit_rate_at_k": round(hit_rate, 4),
    }
