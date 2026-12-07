"""End-to-end FastAPI REST API tests."""

from __future__ import annotations

from fastapi.testclient import TestClient


def test_full_api_lifecycle(client: TestClient):
    # Health
    r = client.get("/health")
    assert r.status_code == 200
    assert r.json()["status"] == "ok"

    # Upload 2 documents
    r1 = client.post(
        "/api/v1/documents/upload",
        files={"file": ("gdpr_policy.txt", b"GDPR requires encrypting customer personal data with AES-256.", "text/plain")},
        data={"author": "LegalTeam", "category": "Policy & Compliance", "source": "wiki"},
    )
    assert r1.status_code == 201
    doc1_id = r1.json()["document"]["id"]

    r2 = client.post(
        "/api/v1/documents/upload",
        files={"file": ("k8s_guide.txt", b"Deploy FastAPI and Qdrant on Kubernetes with Redis workers.", "text/plain")},
        data={"author": "PlatformTeam", "category": "Technical & Engineering", "source": "git"},
    )
    assert r2.status_code == 201
    doc2_id = r2.json()["document"]["id"]

    # List & Get
    listed = client.get("/api/v1/documents", params={"author": "LegalTeam"})
    assert listed.status_code == 200
    assert len(listed.json()) == 1
    assert listed.json()[0]["id"] == doc1_id

    meta = client.get(f"/api/v1/documents/{doc1_id}")
    assert meta.status_code == 200
    assert meta.json()["filename"] == "gdpr_policy.txt"

    # Search
    search = client.post(
        "/api/v1/search",
        json={"query": "encrypting customer personal data", "top_k": 3, "mode": "hybrid"},
    )
    assert search.status_code == 200
    assert search.json()["total"] >= 1

    # Similar
    sim = client.get(f"/api/v1/documents/{doc1_id}/similar")
    assert sim.status_code == 200
    assert len(sim.json()) == 1
    assert sim.json()[0]["document_id"] == doc2_id

    # Classify
    cls_resp = client.post(
        "/api/v1/nlp/classify",
        json={"document_id": doc2_id, "update_document": True},
    )
    assert cls_resp.status_code == 200
    assert cls_resp.json()["predicted_category"]

    # Duplicates & Cluster
    dups = client.post("/api/v1/nlp/duplicates")
    assert dups.status_code == 200

    clusters = client.post("/api/v1/nlp/cluster", json={"min_cluster_size": 2})
    assert clusters.status_code == 200
    assert clusters.json()["total_documents"] == 2

    # RAG
    rag = client.post(
        "/api/v1/rag/ask",
        json={"query": "What encryption does GDPR require?", "top_k": 2},
    )
    assert rag.status_code == 200
    assert len(rag.json()["citations"]) >= 1

    # Evaluation run + dashboard
    eval_run = client.post("/api/v1/evaluate/run", params={"top_k": 3})
    assert eval_run.status_code == 200
    assert "retrieval" in eval_run.json()

    dashboard = client.get("/api/v1/evaluate/dashboard")
    assert dashboard.status_code == 200
    assert "retrieval" in dashboard.json()
    assert "rag" in dashboard.json()
    assert "nlp" in dashboard.json()
    assert "system" in dashboard.json()
    assert "mcp" in dashboard.json()
    assert "api_latency" in dashboard.json()
    assert "regressions" in dashboard.json()

    # Delete
    deleted = client.delete(f"/api/v1/documents/{doc1_id}")
    assert deleted.status_code == 200
    assert client.get(f"/api/v1/documents/{doc1_id}").status_code == 404
