"""Integration tests for the FastAPI application against real persistence layers."""

from __future__ import annotations

import io

import pytest
from fastapi.testclient import TestClient

from backend.db.models import ChunkRecord, DocumentRecord

pytestmark = pytest.mark.integration


def _upload(client: TestClient, filename: str, text: str, **data):
    return client.post(
        "/api/v1/documents/upload",
        files={"file": (filename, text.encode("utf-8"), "text/plain")},
        data=data,
    )


def test_health_endpoint_reports_status(client: TestClient):
    response = client.get("/health")

    assert response.status_code == 200
    assert response.json()["status"] == "ok"


def test_upload_indexes_document_and_chunks(client: TestClient, db_session):
    response = _upload(
        client,
        "policy.txt",
        "Customer records are retained for 7 years and PII is purged afterwards.",
        author="LegalTeam",
        category="Policy & Compliance",
        source="wiki",
    )

    assert response.status_code == 201
    body = response.json()
    assert body["document"]["status"] == "indexed"
    assert body["document"]["chunk_count"] >= 1
    assert body["is_exact_duplicate"] is False

    document_id = body["document"]["id"]
    chunks = db_session.query(ChunkRecord).filter(ChunkRecord.document_id == document_id).all()
    assert chunks
    assert all(chunk.text.strip() for chunk in chunks)


def test_upload_rejects_empty_file(client: TestClient):
    response = client.post(
        "/api/v1/documents/upload",
        files={"file": ("empty.txt", b"", "text/plain")},
    )

    assert response.status_code == 400


def test_upload_rejects_unsupported_type(client: TestClient):
    response = client.post(
        "/api/v1/documents/upload",
        files={"file": ("payload.exe", b"MZ binary", "application/octet-stream")},
    )

    assert response.status_code == 400
    assert "Unsupported file extension" in response.json()["detail"]


def test_upload_rejects_oversized_document(client: TestClient, pipeline, monkeypatch):
    monkeypatch.setattr(pipeline.settings, "max_upload_bytes", 64)

    response = _upload(client, "big.txt", "x" * 512)

    assert response.status_code == 413
    assert "exceeds" in response.json()["detail"]


def test_duplicate_upload_is_flagged(client: TestClient):
    text = "Duplicate content for the duplicate detection path."

    first = _upload(client, "dup.txt", text)
    second = _upload(client, "dup-copy.txt", text)

    assert first.status_code == 201
    assert second.status_code == 201
    assert second.json()["is_exact_duplicate"] is True
    assert second.json()["duplicate_of_id"] == first.json()["document"]["id"]


def test_list_and_filter_documents(client: TestClient):
    _upload(client, "a.txt", "Alpha document about encryption.", author="TeamA", category="Security")
    _upload(client, "b.txt", "Beta document about retention.", author="TeamB", category="Policy")

    listed = client.get("/api/v1/documents", params={"author": "TeamA"})
    filtered = client.get("/api/v1/documents", params={"category": "Policy"})

    assert listed.status_code == 200
    assert len(listed.json()) == 1
    assert listed.json()[0]["author"] == "TeamA"
    assert len(filtered.json()) == 1


def test_list_documents_paginates(client: TestClient):
    for idx in range(5):
        _upload(client, f"doc{idx}.txt", f"Document number {idx} about encryption.")

    page = client.get("/api/v1/documents", params={"limit": 2, "offset": 1})

    assert page.status_code == 200
    assert len(page.json()) == 2


def test_get_document_returns_metadata(client: TestClient):
    created = _upload(client, "meta.txt", "Metadata document about compliance.")
    document_id = created.json()["document"]["id"]

    response = client.get(f"/api/v1/documents/{document_id}")

    assert response.status_code == 200
    assert response.json()["filename"] == "meta.txt"
    assert response.json()["content_hash"]


def test_get_unknown_document_returns_404(client: TestClient):
    assert client.get("/api/v1/documents/missing").status_code == 404


def test_delete_document_removes_it(client: TestClient, db_session):
    created = _upload(client, "delete.txt", "Document that will be deleted.")
    document_id = created.json()["document"]["id"]

    deleted = client.delete(f"/api/v1/documents/{document_id}")

    assert deleted.status_code == 200
    assert client.get(f"/api/v1/documents/{document_id}").status_code == 404
    assert db_session.query(DocumentRecord).filter(DocumentRecord.id == document_id).count() == 0


def test_search_endpoint_supports_all_modes(client: TestClient):
    _upload(client, "search.txt", "Encryption standards for customer personal data.")

    for mode in ("hybrid", "semantic", "keyword"):
        response = client.post(
            "/api/v1/search", json={"query": "encryption standard", "top_k": 3, "mode": mode}
        )
        assert response.status_code == 200
        assert response.json()["mode"] == mode
        assert response.json()["total"] >= 1


def test_search_validates_query(client: TestClient):
    response = client.post("/api/v1/search", json={"query": "", "top_k": 3})

    assert response.status_code == 422


def test_search_rejects_invalid_mode(client: TestClient):
    response = client.post("/api/v1/search", json={"query": "policy", "mode": "telepathy"})

    assert response.status_code == 422


def test_search_applies_metadata_filters(client: TestClient):
    _upload(client, "a.txt", "Team A encryption document.", author="TeamA")
    _upload(client, "b.txt", "Team B encryption document.", author="TeamB")

    response = client.post(
        "/api/v1/search", json={"query": "encryption", "top_k": 5, "author": "TeamA"}
    )

    assert response.status_code == 200
    assert {hit["author"] for hit in response.json()["results"]} == {"TeamA"}


def test_similar_documents_endpoint(client: TestClient):
    first = _upload(client, "a.txt", "Encryption standards for customer data.")
    second = _upload(client, "b.txt", "Encryption standards for customer data.")

    response = client.get(f"/api/v1/documents/{first.json()['document']['id']}/similar")

    assert response.status_code == 200
    assert second.json()["document"]["id"] in {row["document_id"] for row in response.json()}


def test_similar_documents_unknown_id_returns_404(client: TestClient):
    assert client.get("/api/v1/documents/missing/similar").status_code == 404


def test_duplicates_endpoint(client: TestClient):
    text = "Duplicate content across two files."
    _upload(client, "a.txt", text)
    _upload(client, "b.txt", text)

    response = client.post("/api/v1/nlp/duplicates")

    assert response.status_code == 200
    assert len(response.json()["exact_duplicates"]) == 1


def test_duplicates_endpoint_validates_threshold(client: TestClient):
    assert client.post("/api/v1/nlp/duplicates", params={"threshold": 0.1}).status_code == 422


def test_cluster_endpoint(client: TestClient):
    _upload(client, "a.txt", "Encryption standards for customer data.")
    _upload(client, "b.txt", "Encryption standards for customer data.")

    response = client.post("/api/v1/nlp/cluster", json={"min_cluster_size": 2})

    assert response.status_code == 200
    body = response.json()
    assert body["total_documents"] == 2
    assert body["clusters"]


def test_classify_endpoint_with_text(client: TestClient):
    response = client.post(
        "/api/v1/nlp/classify", json={"text": "Encryption standards for customer personal data."}
    )

    assert response.status_code == 200
    assert response.json()["predicted_category"]


def test_classify_endpoint_updates_document_category(client: TestClient, db_session):
    created = _upload(client, "c.txt", "Kubernetes deployment guide for FastAPI services.")
    document_id = created.json()["document"]["id"]

    response = client.post(
        "/api/v1/nlp/classify", json={"document_id": document_id, "update_document": True}
    )

    assert response.status_code == 200
    db_session.expire_all()
    assert db_session.query(DocumentRecord).filter(DocumentRecord.id == document_id).first().category


def test_classify_endpoint_requires_text_or_document(client: TestClient):
    response = client.post("/api/v1/nlp/classify", json={})

    assert response.status_code == 400


def test_classify_unknown_document_returns_404(client: TestClient):
    response = client.post("/api/v1/nlp/classify", json={"document_id": "missing"})

    assert response.status_code == 404


def test_rag_endpoint_returns_citations(client: TestClient):
    _upload(client, "gdpr.txt", "Customer PII must be encrypted at rest using AES-256.")

    response = client.post(
        "/api/v1/rag/ask", json={"query": "How is customer PII encrypted?", "top_k": 3}
    )

    assert response.status_code == 200
    body = response.json()
    assert body["answer"]
    assert body["citations"]
    assert body["model_used"] == "extractive-grounded"


def test_rag_endpoint_with_empty_knowledge_base(client: TestClient):
    response = client.post("/api/v1/rag/ask", json={"query": "anything at all", "top_k": 3})

    assert response.status_code == 200
    assert response.json()["citations"] == []


def test_evaluation_endpoints_return_reports(client: TestClient):
    evaluate = client.post(
        "/api/v1/evaluate/retrieval",
        json={
            "cases": [{"query": "encryption", "expected_doc_ids": []}],
            "k": 3,
            "mode": "hybrid",
        },
    )
    assert evaluate.status_code == 200
    assert "strategies" in evaluate.json()

    dashboard = client.get("/api/v1/evaluate/dashboard")
    assert dashboard.status_code == 200
    body = dashboard.json()
    assert "retrieval" in body
    assert "nlp" in body
    assert "rag" in body
    assert "mcp" in body
    assert "api_latency" in body
    assert "tests" in body


def test_openapi_schema_is_generated(client: TestClient):
    response = client.get("/openapi.json")

    assert response.status_code == 200
    paths = response.json()["paths"]
    assert "/api/v1/documents/upload" in paths
    assert "/api/v1/search" in paths


def test_docx_upload_flow(client: TestClient):
    from docx import Document as DocxDocument

    document = DocxDocument()
    document.add_paragraph("Quarterly revenue grew by 12 percent.")
    buffer = io.BytesIO()
    document.save(buffer)

    response = client.post(
        "/api/v1/documents/upload",
        files={
            "file": (
                "report.docx",
                buffer.getvalue(),
                "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
            )
        },
    )

    assert response.status_code == 201
    assert response.json()["document"]["file_type"] == "docx"
