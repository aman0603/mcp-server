"""Evaluation metric functions across retrieval, NLP, and RAG."""

from backend.evaluation.metrics.classification import compute_classification_metrics
from backend.evaluation.metrics.clustering import compute_clustering_metrics
from backend.evaluation.metrics.rag import compute_rag_metrics
from backend.evaluation.metrics.retrieval import (
    compute_f1_at_k,
    compute_hit_rate_at_k,
    compute_ndcg_at_k,
    compute_precision_at_k,
    compute_recall_at_k,
    compute_reciprocal_rank,
    evaluate_retrieval_query,
)
from backend.evaluation.metrics.similarity import compute_similarity_metrics

__all__ = [
    "compute_classification_metrics",
    "compute_clustering_metrics",
    "compute_f1_at_k",
    "compute_hit_rate_at_k",
    "compute_ndcg_at_k",
    "compute_precision_at_k",
    "compute_rag_metrics",
    "compute_recall_at_k",
    "compute_reciprocal_rank",
    "compute_similarity_metrics",
    "evaluate_retrieval_query",
]
