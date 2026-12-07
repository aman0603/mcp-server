"""4-level evaluation suite (Retrieval, NLP, RAG, System Performance)."""

from backend.evaluation.evaluators.mcp_evaluator import (
    SystemBenchmarkReport,
    evaluate_system_performance,
)
from backend.evaluation.evaluators.rag_evaluator import (
    RAGCase,
    RAGEvaluationReport,
    evaluate_rag,
)
from backend.evaluation.evaluators.retrieval_evaluator import (
    RetrievalCase,
    StrategyComparisonReport,
    evaluate_retrieval_strategies,
)
from backend.evaluation.metrics.classification import compute_classification_metrics
from backend.evaluation.metrics.clustering import compute_clustering_metrics
from backend.evaluation.metrics.rag import compute_rag_metrics
from backend.evaluation.metrics.retrieval import evaluate_retrieval_query
from backend.evaluation.metrics.similarity import compute_similarity_metrics
from backend.evaluation.run_evaluation import run_full_evaluation

__all__ = [
    "RAGCase",
    "RAGEvaluationReport",
    "RetrievalCase",
    "StrategyComparisonReport",
    "SystemBenchmarkReport",
    "compute_classification_metrics",
    "compute_clustering_metrics",
    "compute_rag_metrics",
    "compute_similarity_metrics",
    "evaluate_rag",
    "evaluate_retrieval_query",
    "evaluate_retrieval_strategies",
    "evaluate_system_performance",
    "run_full_evaluation",
]
