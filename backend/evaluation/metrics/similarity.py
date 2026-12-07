"""Semantic similarity metrics: Spearman, Pearson, NDCG@K, Precision@K."""

from __future__ import annotations

import math
from collections.abc import Sequence

import numpy as np
from scipy.stats import pearsonr, spearmanr


def compute_similarity_metrics(
    predicted_scores: Sequence[float],
    human_scores: Sequence[float],
    k: int = 5,
    relevance_threshold: float = 0.7,
) -> dict[str, float]:
    """Evaluate predicted pair similarity scores against human-assigned 0-1 scores."""
    if len(predicted_scores) != len(human_scores) or len(predicted_scores) < 2:
        return {
            "spearman_correlation": 0.0,
            "pearson_correlation": 0.0,
            "ndcg_at_k": 0.0,
            "precision_at_k": 0.0,
            "num_pairs": float(len(predicted_scores)),
        }

    pred = np.asarray(predicted_scores, dtype=np.float64)
    gold = np.asarray(human_scores, dtype=np.float64)

    sp_corr = float(spearmanr(pred, gold).statistic)
    pe_corr = float(pearsonr(pred, gold).statistic)
    if math.isnan(sp_corr):
        sp_corr = 0.0
    if math.isnan(pe_corr):
        pe_corr = 0.0

    # Rank pairs by predicted score descending for NDCG@K and Precision@K
    ranked_indices = np.argsort(-pred)[:k]
    dcg = sum(
        (2.0 ** float(gold[idx]) - 1.0) / math.log2(rank + 1)
        for rank, idx in enumerate(ranked_indices, start=1)
    )
    ideal_indices = np.argsort(-gold)[:k]
    idcg = sum(
        (2.0 ** float(gold[idx]) - 1.0) / math.log2(rank + 1)
        for rank, idx in enumerate(ideal_indices, start=1)
    )
    ndcg = (dcg / idcg) if idcg > 0 else 0.0

    relevant_in_top_k = sum(1 for idx in ranked_indices if gold[idx] >= relevance_threshold)
    precision_at_k = relevant_in_top_k / max(1, len(ranked_indices))

    return {
        "spearman_correlation": round(sp_corr, 4),
        "pearson_correlation": round(pe_corr, 4),
        "ndcg_at_k": round(ndcg, 4),
        "precision_at_k": round(precision_at_k, 4),
        "num_pairs": float(len(predicted_scores)),
    }
