"""Tests for ingestion, hybrid retrieval, NLP, clustering, classification, RAG, and evaluation."""

from __future__ import annotations

from sqlalchemy.orm import Session

from backend.classification.classifier import DocumentClassifier
from backend.clustering.clusterer import cluster_documents
from backend.config import Settings
from backend.embeddings.provider import HashingEmbeddingProvider
from backend.evaluation.evaluators.retrieval_evaluator import (
    RetrievalCase,
    evaluate_retrieval_strategies,
)
from backend.evaluation.metrics.rag import compute_rag_metrics
from backend.evaluation.run_evaluation import run_full_evaluation
from backend.ingestion.pipeline import IngestionPipeline
from backend.nlp.duplicates import detect_duplicates
from backend.nlp.rag import KnowledgeRAG
from backend.nlp.similarity import find_similar_documents
from backend.retrieval.hybrid import HybridRetriever, SearchFilters
from backend.retrieval.qdrant_store import QdrantVectorStore


def _seed_corpus(pipeline: IngestionPipeline, db: Session):
    docs = [
        (
            "privacy_policy_v1.txt",
            b"Customer data privacy policy. All customer PII must be encrypted using AES-256 and retained for at most 365 days under GDPR.",
            "Alice",
            "Policy & Compliance",
            "confluence",
        ),
        (
            "privacy_policy_v2.txt",
            b"Customer data privacy policy. All customer PII must be encrypted using AES-256 and retained for at most 365 days under GDPR.",
            "Alice",
            "Policy & Compliance",
            "sharepoint",
        ),
        (
            "security_encryption.txt",
            b"Enterprise security standards require TLS 1.3 in transit and AES-256 encryption at rest for customer data and backups.",
            "Bob",
            "Security",
            "confluence",
        ),
        (
            "kubernetes_arch.txt",
            b"Microservices architecture runs on Kubernetes with PostgreSQL, Redis queues, and Qdrant vector database for semantic search.",
            "Carol",
            "Technical & Engineering",
            "github",
        ),
        (
            "api_deployment.txt",
            b"FastAPI backend deployment guide for Kubernetes clusters using Docker Compose, Redis Celery workers, and PostgreSQL.",
            "Carol",
            "Technical & Engineering",
            "github",
        ),
    ]
    results = []
    for fname, content, author, cat, src in docs:
        res = pipeline.ingest_bytes(
            db=db,
            raw_bytes=content,
            filename=fname,
            author=author,
            category=cat,
            source=src,
            allow_duplicate=True,
        )
        results.append(res.document)
    return results


def test_hybrid_search_and_metadata_filters(
    db_session: Session,
    pipeline: IngestionPipeline,
    retriever: HybridRetriever,
):
    _seed_corpus(pipeline, db_session)

    hits = retriever.search(db_session, query="customer PII AES-256 encryption", top_k=3)
    assert len(hits) > 0
    assert any("privacy" in h.filename or "security" in h.filename for h in hits)

    filtered = retriever.search(
        db_session,
        query="Kubernetes deployment",
        top_k=5,
        filters=SearchFilters(author="Carol"),
    )
    assert len(filtered) > 0
    assert all(h.author == "Carol" for h in filtered)


def test_similarity_and_duplicate_detection(
    db_session: Session,
    pipeline: IngestionPipeline,
    vector_store: QdrantVectorStore,
):
    docs = _seed_corpus(pipeline, db_session)
    privacy_doc = docs[0]

    similar = find_similar_documents(
        db=db_session, vector_store=vector_store, document_id=privacy_doc.id, top_k=3
    )
    assert len(similar) >= 1
    assert similar[0].filename == "privacy_policy_v2.txt"
    assert similar[0].similarity >= 0.99

    dups = detect_duplicates(db=db_session, vector_store=vector_store, similarity_threshold=0.90)
    assert len(dups.exact_duplicates) == 1
    pair = dups.exact_duplicates[0]
    assert {pair.doc_a_filename, pair.doc_b_filename} == {
        "privacy_policy_v1.txt",
        "privacy_policy_v2.txt",
    }


def test_clustering_and_classification(
    db_session: Session,
    pipeline: IngestionPipeline,
    vector_store: QdrantVectorStore,
    embedder: HashingEmbeddingProvider,
):
    _seed_corpus(pipeline, db_session)

    clustering = cluster_documents(db=db_session, vector_store=vector_store, min_cluster_size=2)
    assert clustering.total_documents == 5
    assert len(clustering.clusters) >= 1

    classifier = DocumentClassifier(embedder=embedder)
    res = classifier.classify_text(
        "Kubernetes microservices deployment with PostgreSQL database and FastAPI architecture"
    )
    assert res.predicted_category == "Technical & Engineering"
    assert 0.0 < res.confidence <= 1.0


def test_rag_and_evaluation(
    db_session: Session,
    pipeline: IngestionPipeline,
    retriever: HybridRetriever,
    embedder: HashingEmbeddingProvider,
    test_settings: Settings,
):
    docs = _seed_corpus(pipeline, db_session)
    rag = KnowledgeRAG(retriever=retriever, settings=test_settings)

    resp = rag.ask(db=db_session, query="How is customer PII encrypted and retained?", top_k=3)
    assert resp.model_used == "extractive-grounded"
    assert len(resp.citations) > 0
    rag_scores = compute_rag_metrics(
        response=resp,
        expected_answer="Customer PII must be encrypted using AES-256 and retained for at most 365 days.",
        expected_doc_ids=[docs[0].id],
    )
    assert rag_scores["citation_accuracy"] == 1.0
    assert rag_scores["faithfulness"] > 0.0

    report = evaluate_retrieval_strategies(
        db=db_session,
        retriever=retriever,
        cases=[
            RetrievalCase(
                query="Kubernetes PostgreSQL deployment",
                expected_doc_ids=[docs[3].id, docs[4].id],
            )
        ],
        k=3,
    )
    assert set(report.strategies.keys()) == {"keyword", "semantic", "hybrid"}
    assert report.strategies["hybrid"].recall_at_k > 0.0
    assert report.strategies["hybrid"].mrr > 0.0

    full = run_full_evaluation(settings=test_settings, embedder=embedder, top_k=3, save_report=False)
    assert "retrieval" in full and "nlp" in full and "rag" in full and "system" in full
    assert full["system"]["tool_success_rate"] == 1.0
    assert full["system"]["edge_cases_passed"] == full["system"]["edge_cases_total"]
