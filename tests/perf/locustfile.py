"""Locust load-testing scenarios for search, ingestion, RAG and MCP-style calls.

Run headless through ``scripts/run_load_test.py`` or directly with locust:

    locust -f tests/perf/locustfile.py --host http://127.0.0.1:8000 --headless \
        -u 10 -r 5 -t 30s --csv results/load --html results/load.html
"""

from __future__ import annotations

import os
import uuid

from locust import HttpUser, between, events, task

API_KEY = os.environ.get("EKS_LOAD_API_KEY", "")
HEADERS = {"X-API-Key": API_KEY} if API_KEY else {}

SEED_DOCUMENTS = [
    (
        "load_retention.txt",
        "Corporate Data Retention Policy: Customer records must be retained for 7 years and PII "
        "is anonymized afterwards.",
    ),
    (
        "load_encryption.txt",
        "Encryption Standard: Customer personal data must be encrypted at rest using AES-256 and "
        "in transit with TLS 1.3.",
    ),
    (
        "load_deployment.txt",
        "Deployment Guide: The FastAPI backend and Qdrant database are deployed on Kubernetes "
        "with horizontal pod autoscaling.",
    ),
]

QUERIES = [
    "How long are customer records retained?",
    "What encryption protects customer data?",
    "How is the API deployed on Kubernetes?",
]


class KnowledgeBaseUser(HttpUser):
    """Simulates a knowledge-base consumer."""

    wait_time = between(0.1, 0.5)
    host = os.environ.get("EKS_LOAD_HOST", "http://127.0.0.1:8000")

    def on_start(self):
        self.tenant = uuid.uuid4().hex[:8]
        self.headers = dict(HEADERS)
        self.headers["X-Load-Run"] = self.tenant

    @task(5)
    def search(self):
        query = QUERIES[len(self.environment.runner.user_classes) % len(QUERIES)]
        self.client.post(
            "/api/v1/search",
            json={"query": query, "top_k": 5, "mode": "hybrid"},
            headers=self.headers,
            name="POST /api/v1/search",
        )

    @task(2)
    def rag(self):
        self.client.post(
            "/api/v1/rag/ask",
            json={"query": QUERIES[0], "top_k": 3},
            headers=self.headers,
            name="POST /api/v1/rag/ask",
        )

    @task(1)
    def ingest(self):
        filename = f"load_{uuid.uuid4().hex[:8]}.txt"
        content = f"Load test document {uuid.uuid4().hex}. Encryption standards apply."
        self.client.post(
            "/api/v1/documents/upload",
            files={"file": (filename, content.encode("utf-8"), "text/plain")},
            data={"author": "LoadTest", "category": "Technical & Engineering"},
            headers=self.headers,
            name="POST /api/v1/documents/upload",
        )

    @task(1)
    def list_documents(self):
        self.client.get(
            "/api/v1/documents",
            params={"limit": 20},
            headers=self.headers,
            name="GET /api/v1/documents",
        )


@events.test_start.add_listener
def _on_test_start(**_kwargs):
    print("Load test started", flush=True)


@events.test_stop.add_listener
def _on_test_stop(**_kwargs):
    print("Load test finished", flush=True)
