"""End-to-end tests: upload -> index -> search -> analyse -> answer with citations."""

from __future__ import annotations

import pytest
from fastapi.testclient import TestClient

from backend.db.models import ChunkRecord, DocumentRecord

pytestmark = pytest.mark.e2e

GROUND_TRUTH = {
    "retention": "retention.txt",
    "encryption": "encryption.txt",
    "kubernetes": "kubernetes.txt",
    "finance": "finance.txt",
    "hr": "hr.txt",
    "legal": "legal.txt",
}


def _upload(e2e_client: TestClient, filename: str, text: str, **data):
    return e2e_client.post(
        "/api/v1/documents/upload",
        files={"file": (filename, text.encode("utf-8"), "text/plain")},
        data=data,
    )


@pytest.fixture()
def knowledge_base(e2e_client: TestClient) -> dict:
    """Upload the six-document corpus used by the end-to-end assertions."""
    documents = {
        "retention.txt": (
            "Corporate Data Retention Policy: Customer records and transaction logs must be "
            "retained for 7 years to satisfy regulatory audits, after which PII is anonymized "
            "or purged.",
            "LegalTeam",
            "Policy & Compliance",
        ),
        "encryption.txt": (
            "GDPR Customer Data Privacy Standard: All customer personal identifiable "
            "information (PII) must be encrypted at rest using AES-256 and processed only with "
            "explicit consent.",
            "SecurityTeam",
            "Security",
        ),
        "kubernetes.txt": (
            "Kubernetes Deployment Guide: The FastAPI backend, Celery workers, Redis broker, "
            "and Qdrant vector database are deployed via Helm charts with horizontal pod "
            "autoscaling.",
            "PlatformTeam",
            "Technical & Engineering",
        ),
        "finance.txt": (
            "Q3 Financial Forecast: Projected enterprise SaaS revenue is 14.2M USD with a 78 "
            "percent gross margin and disciplined cloud infrastructure expense management.",
            "FinanceTeam",
            "Financial",
        ),
        "hr.txt": (
            "Employee Leave Policy: Full-time employees accrue 20 days of paid annual leave, "
            "10 days of sick leave, and 12 weeks of paid parental leave per calendar year.",
            "PeopleTeam",
            "Human Resources",
        ),
        "legal.txt": (
            "Master Services Agreement: Defines intellectual property ownership, mutual "
            "indemnification, limitation of liability, and governing law for enterprise "
            "software licensing.",
            "LegalTeam",
            "Legal & Contracts",
        ),
        "zero_trust.txt": (
            "Zero Trust Security Architecture: Every microservice and API endpoint requires "
            "mutual TLS 1.3 authentication, short-lived JWT tokens, and role-based access "
            "control to prevent unauthorized access.",
            "SecurityTeam",
            "Security",
        ),
    }

    ids = {}
    for filename, (text, author, category) in documents.items():
        response = _upload(e2e_client, filename, text, author=author, category=category, source="e2e")
        assert response.status_code == 201, response.text
        ids[filename] = response.json()["document"]["id"]
    return ids


def test_upload_extracts_chunks_and_indexes_vectors(e2e_client: TestClient, db_session):
    response = _upload(
        e2e_client,
        "extraction.txt",
        "Customer records are retained for 7 years and PII is purged afterwards.",
    )
    document_id = response.json()["document"]["id"]

    document = db_session.query(DocumentRecord).filter_by(id=document_id).one()
    chunks = db_session.query(ChunkRecord).filter_by(document_id=document_id).all()

    assert document.status == "indexed"
    assert document.char_count > 0
    assert document.chunk_count == len(chunks) >= 1
    assert "retained" in chunks[0].text


def test_search_finds_the_expected_document(e2e_client: TestClient, knowledge_base):
    response = e2e_client.post(
        "/api/v1/search", json={"query": "AES-256 encryption at rest", "top_k": 5}
    )
    assert response.status_code == 200

    filenames = {hit["filename"] for hit in response.json()["results"]}
    assert "encryption.txt" in filenames
    assert all(hit["score"] > 0 for hit in response.json()["results"])


def test_search_returns_relevant_document_for_every_question(e2e_client: TestClient, knowledge_base):
    cases = [
        ("How long are customer records retained?", "retention.txt"),
        ("What encryption protects customer PII?", "encryption.txt"),
        ("How is Qdrant deployed on Kubernetes?", "kubernetes.txt"),
        ("What is the Q3 revenue forecast?", "finance.txt"),
        ("How much annual leave do employees get?", "hr.txt"),
        ("What does the MSA say about indemnification?", "legal.txt"),
    ]

    for query, expected_file in cases:
        response = e2e_client.post("/api/v1/search", json={"query": query, "top_k": 5})
        assert response.status_code == 200
        filenames = {hit["filename"] for hit in response.json()["results"]}
        assert expected_file in filenames, f"{query!r} -> {filenames}"


def test_similar_documents_returns_semantically_close_document(e2e_client: TestClient, knowledge_base):
    response = e2e_client.get(
        f"/api/v1/documents/{knowledge_base['encryption.txt']}/similar", params={"top_k": 3}
    )

    assert response.status_code == 200
    results = response.json()
    assert results
    similarities = [row["similarity"] for row in results]
    assert similarities == sorted(similarities, reverse=True)


def test_classification_assigns_expected_categories(e2e_client: TestClient, knowledge_base):
    expectations = {
        "encryption.txt": "Policy & Compliance",
        "zero_trust.txt": "Security",
        "hr.txt": "Human Resources",
        "kubernetes.txt": "Technical & Engineering",
    }

    for filename, expected in expectations.items():
        response = e2e_client.post(
            "/api/v1/nlp/classify", json={"document_id": knowledge_base[filename]}
        )
        assert response.status_code == 200
        assert response.json()["predicted_category"] == expected


def test_clustering_groups_the_corpus(e2e_client: TestClient, knowledge_base):
    response = e2e_client.post("/api/v1/nlp/cluster", json={"min_cluster_size": 2})

    assert response.status_code == 200
    body = response.json()
    assert body["total_documents"] == 7
    assert body["clusters"]
    clustered = {doc["filename"] for cluster in body["clusters"] for doc in cluster["documents"]}
    assert len(clustered) >= 5


def test_rag_answer_contains_expected_facts_and_citations(e2e_client: TestClient, knowledge_base):
    response = e2e_client.post(
        "/api/v1/rag/ask",
        json={"query": "How long must customer records be retained?", "top_k": 3},
    )

    assert response.status_code == 200
    body = response.json()
    assert body["citations"]
    assert "7 years" in body["answer"]
    assert body["model_used"] == "extractive-grounded"
    cited_filenames = {citation["filename"] for citation in body["citations"]}
    assert "retention.txt" in cited_filenames


def test_rag_answer_is_grounded_in_citations(e2e_client: TestClient, knowledge_base):
    response = e2e_client.post(
        "/api/v1/rag/ask",
        json={"query": "What encryption standard is required for customer PII?", "top_k": 3},
    )

    body = response.json()
    assert "AES-256" in body["answer"]
    assert body["citations"]
    assert all(citation["excerpt"] for citation in body["citations"])


def test_duplicate_detection_across_the_corpus(e2e_client: TestClient, knowledge_base):
    _upload(
        e2e_client,
        "retention-copy.txt",
        "Corporate Data Retention Policy: Customer records and transaction logs must be "
        "retained for 7 years to satisfy regulatory audits, after which PII is anonymized "
        "or purged.",
    )

    response = e2e_client.post("/api/v1/nlp/duplicates")

    assert response.status_code == 200
    assert len(response.json()["exact_duplicates"]) == 1


def test_full_workflow_from_upload_to_cited_answer(e2e_client: TestClient, knowledge_base, db_session):
    created = _upload(
        e2e_client,
        "incident_runbook.txt",
        "Security Incident Response Runbook: Suspected data breaches must be escalated to the "
        "SOC within 30 minutes and contained via automated credential rotation.",
        author="SecurityTeam",
        category="Security",
    )
    assert created.status_code == 201
    document_id = created.json()["document"]["id"]

    assert db_session.query(DocumentRecord).filter_by(id=document_id).one().status == "indexed"

    search = e2e_client.post(
        "/api/v1/search", json={"query": "breach escalation deadline", "top_k": 5}
    )
    assert "incident_runbook.txt" in {hit["filename"] for hit in search.json()["results"]}

    rag = e2e_client.post(
        "/api/v1/rag/ask", json={"query": "How quickly must breaches be escalated?", "top_k": 3}
    )
    assert rag.status_code == 200
    assert "30 minutes" in rag.json()["answer"]
    assert rag.json()["citations"]

    metadata = e2e_client.get(f"/api/v1/documents/{document_id}")
    assert metadata.json()["category"] == "Security"
