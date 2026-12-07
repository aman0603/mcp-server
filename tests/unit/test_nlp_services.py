"""Unit tests for semantic similarity, duplicate detection and clustering services."""

from __future__ import annotations

import numpy as np
import pytest

from backend.clustering.clusterer import _extract_cluster_keywords, cluster_documents
from backend.embeddings.provider import HashingEmbeddingProvider
from backend.ingestion.pipeline import IngestionPipeline
from backend.nlp.duplicates import detect_duplicates
from backend.nlp.similarity import find_similar_documents
from backend.retrieval.qdrant_store import QdrantVectorStore


@pytest.fixture()
def store() -> QdrantVectorStore:
    return QdrantVectorStore(collection_name="unit_chunks", dimension=256, location=":memory:")


@pytest.fixture()
def service(
    store: QdrantVectorStore, db_session, test_settings
) -> IngestionPipeline:
    return IngestionPipeline(
        vector_store=store,
        embedder=HashingEmbeddingProvider(dimension=256),
        settings=test_settings,
    )


def _ingest(service: IngestionPipeline, db_session, name: str, text: str, **kwargs):
    return service.ingest_bytes(
        db=db_session,
        raw_bytes=text.encode("utf-8"),
        filename=name,
        allow_duplicate=True,
        **kwargs,
    )


def test_similarity_returns_other_documents_only(service, store, db_session):
    first = _ingest(service, db_session, "a.txt", "Encryption standards for customer data.")
    second = _ingest(service, db_session, "b.txt", "Encryption standards for customer data.")

    results = find_similar_documents(
        db=db_session, vector_store=store, document_id=first.document.id, top_k=5
    )

    assert second.document.id in {r.document_id for r in results}
    assert first.document.id not in {r.document_id for r in results}


def test_similarity_is_sorted_descending(service, store, db_session):
    first = _ingest(service, db_session, "a.txt", "Customer data retention is 24 months.")
    _ingest(service, db_session, "b.txt", "Customer data retention is 24 months.")
    _ingest(service, db_session, "c.txt", "Kubernetes ingress and autoscaling guide.")

    results = find_similar_documents(
        db=db_session, vector_store=store, document_id=first.document.id, top_k=5
    )

    scores = [r.similarity for r in results]
    assert scores == sorted(scores, reverse=True)


def test_similarity_raises_for_unknown_document(service, store, db_session):
    with pytest.raises(ValueError, match="not found"):
        find_similar_documents(
            db=db_session, vector_store=store, document_id="missing-id", top_k=5
        )


def test_similarity_respects_tenant_boundary(service, store, db_session):
    first = _ingest(service, db_session, "a.txt", "Shared content about encryption.", tenant_id="t1")
    _ingest(service, db_session, "b.txt", "Shared content about encryption.", tenant_id="t2")

    results = find_similar_documents(
        db=db_session,
        vector_store=store,
        document_id=first.document.id,
        top_k=5,
        tenant_id="t1",
    )

    assert results == []


def test_duplicate_detection_finds_exact_duplicates(service, store, db_session):
    text = "Identical policy content for duplicate detection."
    first = _ingest(service, db_session, "a.txt", text)
    second = _ingest(service, db_session, "b.txt", text)

    group = detect_duplicates(db=db_session, vector_store=store, similarity_threshold=0.99)

    assert len(group.exact_duplicates) == 1
    pair = group.exact_duplicates[0]
    assert {pair.doc_a_id, pair.doc_b_id} == {first.document.id, second.document.id}
    assert pair.duplicate_type == "exact"
    assert pair.similarity == 1.0


def test_duplicate_detection_finds_near_duplicates(service, store, db_session):
    first = _ingest(
        service,
        db_session,
        "a.txt",
        "Customer records are retained for twenty four months and encrypted with AES-256.",
    )
    _ingest(
        service,
        db_session,
        "b.txt",
        "Customer records are retained for 24 months and encrypted using AES-256 encryption.",
    )

    group = detect_duplicates(db=db_session, vector_store=store, similarity_threshold=0.5)

    assert len(group.near_duplicates) == 1
    assert group.near_duplicates[0].similarity >= 0.5
    assert first.document.id in {group.near_duplicates[0].doc_a_id, group.near_duplicates[0].doc_b_id}


def test_duplicate_detection_respects_tenant_boundary(service, store, db_session):
    text = "Identical policy content for duplicate detection."
    _ingest(service, db_session, "a.txt", text, tenant_id="t1")
    _ingest(service, db_session, "b.txt", text, tenant_id="t2")

    group = detect_duplicates(
        db=db_session, vector_store=store, similarity_threshold=0.9, tenant_id="t1"
    )

    assert group.exact_duplicates == []
    assert group.near_duplicates == []


def test_clustering_groups_similar_documents(service, store, db_session):
    _ingest(service, db_session, "a.txt", "Encryption standards for customer personal data.")
    _ingest(service, db_session, "b.txt", "Encryption standards for customer personal data.")
    _ingest(service, db_session, "c.txt", "Kubernetes ingress controller deployment steps.")

    result = cluster_documents(db=db_session, vector_store=store, min_cluster_size=2)

    assert result.total_documents == 3
    assert result.clusters
    clustered_ids = {d.document_id for c in result.clusters for d in c.documents}
    assert len(clustered_ids) >= 2


def test_clustering_with_empty_corpus_returns_empty_result(store, db_session):
    result = cluster_documents(db=db_session, vector_store=store, min_cluster_size=2)

    assert result.total_documents == 0
    assert result.clusters == []
    assert result.noise_documents == []


def test_clustering_below_min_cluster_size_returns_noise(service, store, db_session):
    _ingest(service, db_session, "a.txt", "Only one document here.")

    result = cluster_documents(db=db_session, vector_store=store, min_cluster_size=5)

    assert result.clusters == []
    assert len(result.noise_documents) == 1


def test_clustering_respects_tenant_boundary(service, store, db_session):
    _ingest(service, db_session, "a.txt", "Encryption standards.", tenant_id="t1")
    _ingest(service, db_session, "b.txt", "Encryption standards.", tenant_id="t2")

    result = cluster_documents(
        db=db_session, vector_store=store, min_cluster_size=2, tenant_id="t1"
    )

    assert result.total_documents == 1


def test_cluster_keywords_are_extracted_from_member_texts():
    keywords = _extract_cluster_keywords(
        [
            "encryption standards for customer data at rest",
            "encryption keys rotate automatically for customer data",
        ],
        top_n=3,
    )

    assert keywords
    assert len(keywords) <= 3
    assert all(isinstance(k, str) for k in keywords)


def test_cluster_keywords_handle_empty_text():
    assert _extract_cluster_keywords([]) == []
    assert _extract_cluster_keywords(["", "  "]) == []


def test_cluster_keywords_ignore_stopword_only_text():
    assert _extract_cluster_keywords(["the and of", "the of and"]) == []


def test_centroids_are_unit_norm(service, store, db_session):
    doc = _ingest(service, db_session, "a.txt", "Some text for centroid computation.")

    centroids = store.get_document_centroids([doc.document.id])

    vector = centroids[doc.document.id]
    assert isinstance(vector, np.ndarray)
    assert pytest.approx(1.0, abs=1e-5) == float(np.linalg.norm(vector))
