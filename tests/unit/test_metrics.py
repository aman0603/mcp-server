"""Unit tests for every evaluation metric implementation."""

from __future__ import annotations

import math

import numpy as np
import pytest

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
from backend.nlp.rag import Citation, RAGResponse


def test_precision_at_k_counts_hits_in_top_k():
    assert compute_precision_at_k(["a", "b", "c"], {"a"}, k=2) == 0.5
    assert compute_precision_at_k(["a", "b"], {"a", "b"}, k=2) == 1.0
    assert compute_precision_at_k(["x", "y"], {"a"}, k=2) == 0.0


def test_precision_at_k_handles_empty_retrieval():
    assert compute_precision_at_k([], {"a"}, k=5) == 0.0


def test_recall_at_k_normalises_by_relevant_count():
    assert compute_recall_at_k(["a"], {"a", "b", "c", "d"}, k=5) == 0.25
    assert compute_recall_at_k(["a", "b"], {"a"}, k=5) == 1.0


def test_recall_at_k_without_relevant_set_is_zero():
    assert compute_recall_at_k(["a"], set(), k=5) == 0.0


def test_f1_at_k_harmonic_mean():
    assert compute_f1_at_k(1.0, 1.0) == 1.0
    assert compute_f1_at_k(0.5, 0.5) == 0.5
    assert compute_f1_at_k(0.0, 0.0) == 0.0
    assert compute_f1_at_k(1.0, 0.0) == 0.0


def test_reciprocal_rank_uses_first_hit_position():
    assert compute_reciprocal_rank(["x", "y", "a"], {"a"}) == pytest.approx(1 / 3)
    assert compute_reciprocal_rank(["a", "y"], {"a"}) == 1.0
    assert compute_reciprocal_rank(["x", "y"], {"a"}) == 0.0


def test_hit_rate_at_k():
    assert compute_hit_rate_at_k(["x", "a"], {"a"}, k=2) == 1.0
    assert compute_hit_rate_at_k(["x", "a"], {"a"}, k=1) == 0.0
    assert compute_hit_rate_at_k([], {"a"}, k=5) == 0.0


def test_ndcg_at_k_perfect_ranking_is_one():
    grades = {"a": 3.0, "b": 2.0}
    assert compute_ndcg_at_k(["a", "b"], grades, k=2) == pytest.approx(1.0)


def test_ndcg_at_k_rewards_earlier_relevant_documents():
    grades = {"a": 2.0, "b": 1.0}
    best = compute_ndcg_at_k(["a", "b"], grades, k=2)
    worst = compute_ndcg_at_k(["b", "a"], grades, k=2)

    assert best > worst
    assert best == pytest.approx(1.0)


def test_ndcg_at_k_edge_cases():
    assert compute_ndcg_at_k([], {"a": 1.0}, k=5) == 0.0
    assert compute_ndcg_at_k(["a"], {}, k=5) == 0.0
    assert compute_ndcg_at_k(["x"], {"a": 1.0}, k=5) == 0.0


def test_evaluate_retrieval_query_returns_all_metrics():
    result = evaluate_retrieval_query(["a", "x"], ["a"], k=2)

    assert set(result) == {
        "precision_at_k",
        "recall_at_k",
        "f1_at_k",
        "reciprocal_rank",
        "ndcg_at_k",
        "hit_rate_at_k",
    }
    assert result["precision_at_k"] == 0.5
    assert result["recall_at_k"] == 1.0
    assert result["hit_rate_at_k"] == 1.0


def test_classification_metrics_on_perfect_predictions():
    metrics = compute_classification_metrics(["a", "b", "a"], ["a", "b", "a"])

    assert metrics["accuracy"] == 1.0
    assert metrics["macro_f1"] == 1.0
    assert metrics["confusion_matrix"] == [[2, 0], [0, 1]]
    assert metrics["per_class"]["a"]["support"] == 2


def test_classification_metrics_on_mixed_predictions():
    metrics = compute_classification_metrics(["a", "b", "c"], ["a", "a", "c"])

    assert 0.0 < metrics["accuracy"] < 1.0
    assert 0.0 < metrics["macro_precision"] <= 1.0
    assert 0.0 < metrics["macro_recall"] <= 1.0
    assert 0.0 < metrics["macro_f1"] <= 1.0
    assert len(metrics["confusion_matrix"]) == 3


def test_classification_metrics_empty_input_is_safe():
    metrics = compute_classification_metrics([], [])

    assert metrics["accuracy"] == 0.0
    assert metrics["macro_f1"] == 0.0
    assert metrics["confusion_matrix"] == []


def test_classification_metrics_length_mismatch_is_safe():
    metrics = compute_classification_metrics(["a"], ["a", "b"])

    assert metrics["accuracy"] == 0.0


def test_clustering_metrics_perfect_partition():
    embeddings = np.array([[0.0, 0.0], [0.1, 0.0], [5.0, 5.0], [5.1, 5.0]])
    predicted = [0, 0, 1, 1]
    truth = ["a", "a", "b", "b"]

    metrics = compute_clustering_metrics(embeddings, predicted, truth)

    assert metrics["adjusted_rand_index"] == 1.0
    assert metrics["normalized_mutual_info"] == 1.0
    assert metrics["silhouette_score"] > 0.5
    assert metrics["noise_ratio"] == 0.0
    assert metrics["num_clusters"] == 2.0


def test_clustering_metrics_include_noise_ratio():
    embeddings = np.array([[0.0, 0.0], [0.1, 0.0], [5.0, 5.0], [9.0, 9.0]])
    metrics = compute_clustering_metrics(embeddings, [0, 0, 1, -1], ["a", "a", "b", "c"])

    assert metrics["noise_ratio"] == 0.25
    assert metrics["num_clusters"] == 2.0


def test_clustering_metrics_empty_input():
    metrics = compute_clustering_metrics(np.zeros((0, 2)), [], None)

    assert metrics["adjusted_rand_index"] == 0.0
    assert metrics["num_clusters"] == 0.0


def test_clustering_metrics_single_cluster_has_no_silhouette():
    embeddings = np.array([[0.0, 0.0], [0.1, 0.0]])
    metrics = compute_clustering_metrics(embeddings, [0, 0], ["a", "b"])

    assert metrics["silhouette_score"] == 0.0
    assert metrics["adjusted_rand_index"] == 0.0
    assert metrics["num_clusters"] == 1.0


def test_similarity_metrics_perfect_correlation():
    scores = [0.9, 0.5, 0.2, 0.1]
    metrics = compute_similarity_metrics(scores, scores)

    assert metrics["spearman_correlation"] == pytest.approx(1.0)
    assert metrics["pearson_correlation"] == pytest.approx(1.0)
    assert metrics["ndcg_at_k"] == pytest.approx(1.0)


def test_similarity_metrics_inverted_correlation():
    metrics = compute_similarity_metrics([0.1, 0.2, 0.3], [0.3, 0.2, 0.1])

    assert metrics["spearman_correlation"] == pytest.approx(-1.0)


def test_similarity_metrics_insufficient_pairs():
    metrics = compute_similarity_metrics([0.5], [0.5])

    assert metrics["spearman_correlation"] == 0.0
    assert metrics["num_pairs"] == 1.0


def test_similarity_metrics_length_mismatch():
    metrics = compute_similarity_metrics([0.1, 0.2], [0.1])

    assert metrics["spearman_correlation"] == 0.0


def _rag_response(answer: str, excerpts: list[str]) -> RAGResponse:
    return RAGResponse(
        query="What encryption is required for customer data?",
        answer=answer,
        citations=[
            Citation(
                citation_id=idx,
                document_id=f"doc-{idx}",
                filename=f"file{idx}.txt",
                title=None,
                chunk_index=0,
                excerpt=excerpt,
                score=1.0,
            )
            for idx, excerpt in enumerate(excerpts, start=1)
        ],
        model_used="extractive-grounded",
    )


def test_rag_metrics_faithful_answer():
    response = _rag_response(
        "Customer data is encrypted with AES-256 at rest [1].",
        ["Customer data is encrypted with AES-256 at rest and TLS 1.3 in transit."],
    )

    metrics = compute_rag_metrics(response, expected_answer="AES-256 encryption at rest")

    assert metrics["faithfulness"] == 1.0
    assert metrics["hallucination_rate"] == 0.0
    assert metrics["citation_accuracy"] == 1.0
    assert metrics["answer_relevancy"] > 0.0


def test_rag_metrics_hallucinated_answer_is_penalised():
    response = _rag_response(
        "Revenue tripled in Q3 and profits reached one billion dollars [1].",
        ["Customer data is encrypted with AES-256 at rest."],
    )

    metrics = compute_rag_metrics(response, expected_answer="AES-256 encryption at rest")

    assert metrics["faithfulness"] == 0.0
    assert metrics["hallucination_rate"] == 1.0


def test_rag_metrics_invalid_citation_marker_is_penalised():
    response = _rag_response(
        "Customer data is encrypted with AES-256 at rest [9].",
        ["Customer data is encrypted with AES-256 at rest."],
    )

    metrics = compute_rag_metrics(response, expected_answer="AES-256")

    assert metrics["citation_accuracy"] == 0.0


def test_rag_metrics_context_precision_and_recall():
    response = _rag_response(
        "Customer data is encrypted with AES-256 at rest [1].",
        ["Customer data is encrypted with AES-256 at rest."],
    )

    metrics = compute_rag_metrics(
        response, expected_answer="AES-256", expected_doc_ids=["doc-1", "doc-2"]
    )

    assert metrics["context_precision"] == 1.0
    assert metrics["context_recall"] == 0.5


def test_rag_metrics_with_no_citations():
    response = RAGResponse(
        query="unknown topic",
        answer="No relevant documents were found in the knowledge base to answer this question.",
        citations=[],
        model_used="extractive-grounded",
    )

    metrics = compute_rag_metrics(response, expected_answer="anything")

    assert metrics["citation_accuracy"] == 1.0
    assert metrics["context_precision"] == 0.0


def test_ndcg_uses_log_discount_formula():
    grades = {"a": 1.0}
    value = compute_ndcg_at_k(["a"], grades, k=1)

    assert math.isclose(value, 1.0)
