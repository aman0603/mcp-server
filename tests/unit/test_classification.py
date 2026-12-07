"""Unit tests for zero-shot document classification."""

from __future__ import annotations

import pytest

from backend.classification.classifier import DEFAULT_CATEGORIES, DocumentClassifier
from backend.embeddings.provider import HashingEmbeddingProvider


@pytest.fixture()
def classifier() -> DocumentClassifier:
    return DocumentClassifier(embedder=HashingEmbeddingProvider(dimension=256))


def test_empty_text_is_unclassified(classifier: DocumentClassifier):
    result = classifier.classify_text("   ")

    assert result.predicted_category == "Unclassified"
    assert result.confidence == 0.0
    assert result.scores == []


def test_result_scores_are_ranked_and_sum_to_one(classifier: DocumentClassifier):
    result = classifier.classify_text("Encryption standards for customer personal data.")

    scores = [s.score for s in result.scores]
    assert scores == sorted(scores, reverse=True)
    assert abs(sum(scores) - 1.0) < 1e-3
    assert result.predicted_category == result.scores[0].category


def test_scores_cover_every_default_category(classifier: DocumentClassifier):
    result = classifier.classify_text("Kubernetes deployment of FastAPI services.")

    assert {s.category for s in result.scores} == set(DEFAULT_CATEGORIES)


def test_candidate_categories_restrict_the_label_space(classifier: DocumentClassifier):
    result = classifier.classify_text(
        "Kubernetes deployment of FastAPI services.",
        candidate_categories=["Technical & Engineering", "Financial"],
    )

    assert {s.category for s in result.scores} == {"Technical & Engineering", "Financial"}
    assert result.predicted_category in {"Technical & Engineering", "Financial"}


def test_unknown_candidate_category_still_yields_a_score(classifier: DocumentClassifier):
    result = classifier.classify_text("text", candidate_categories=["Marketing"])

    assert result.predicted_category == "Marketing"
    assert len(result.scores) == 1


def test_custom_category_map_is_used():
    classifier = DocumentClassifier(
        embedder=HashingEmbeddingProvider(dimension=64),
        categories={"Legal Notices": "contract agreement indemnity liability"},
    )

    result = classifier.classify_text("This agreement contains indemnification clauses.")

    assert result.predicted_category == "Legal Notices"


def test_label_embeddings_are_cached(classifier: DocumentClassifier, monkeypatch):
    label_calls = {"count": 0}
    original = classifier.embedder.embed_texts

    def _counting(texts):
        if len(texts) == len(DEFAULT_CATEGORIES) and texts[0].startswith("Policy & Compliance:"):
            label_calls["count"] += 1
        return original(texts)

    monkeypatch.setattr(classifier.embedder, "embed_texts", _counting)
    classifier.classify_text("first document about retention")
    classifier.classify_text("second document about encryption")

    assert label_calls["count"] == 1


def test_long_text_is_truncated_before_embedding(classifier: DocumentClassifier):
    result = classifier.classify_text("a" * 10_000)

    assert result.predicted_category in set(DEFAULT_CATEGORIES)
