"""Latency characterisation tests.

These are not hard performance gates; they record the current latency envelope
so an accidental order-of-magnitude regression is caught.
"""

from __future__ import annotations

import statistics
import time
from collections.abc import Callable

import pytest

from backend.nlp.rag import KnowledgeRAG
from backend.retrieval.hybrid import HybridRetriever

pytestmark = pytest.mark.perf

SEARCH_BUDGET_MS = 250.0
RAG_BUDGET_MS = 500.0
INGEST_BUDGET_MS = 1000.0


def _measure(fn: Callable[[], object], iterations: int = 30) -> dict[str, float]:
    samples: list[float] = []
    fn()
    for _ in range(iterations):
        start = time.perf_counter()
        fn()
        samples.append((time.perf_counter() - start) * 1000.0)
    samples.sort()
    return {
        "p50_ms": round(statistics.median(samples), 3),
        "p95_ms": round(samples[min(len(samples) - 1, int(len(samples) * 0.95))], 3),
        "p99_ms": round(samples[min(len(samples) - 1, int(len(samples) * 0.99))], 3),
        "mean_ms": round(statistics.fmean(samples), 3),
        "iterations": float(iterations),
    }


def test_search_latency_profile(retriever: HybridRetriever, db_session, seeded_corpus):
    result = _measure(
        lambda: retriever.search(db=db_session, query="data retention policy", top_k=5)
    )

    assert result["p95_ms"] < SEARCH_BUDGET_MS, result


def test_rag_latency_profile(retriever: HybridRetriever, test_settings, db_session, seeded_corpus):
    rag = KnowledgeRAG(retriever=retriever, settings=test_settings)

    result = _measure(
        lambda: rag.ask(db=db_session, query="What is the retention policy?", top_k=3)
    )

    assert result["p95_ms"] < RAG_BUDGET_MS, result


def test_ingestion_latency_profile(pipeline, db_session):
    counter = {"n": 0}

    def _ingest():
        counter["n"] += 1
        pipeline.ingest_bytes(
            db=db_session,
            raw_bytes=f"Latency probe document number {counter['n']}.".encode(),
            filename=f"probe-{counter['n']}.txt",
            allow_duplicate=True,
        )

    result = _measure(_ingest, iterations=10)

    assert result["p95_ms"] < INGEST_BUDGET_MS, result


def test_bm25_scales_with_corpus_size(retriever: HybridRetriever, db_session, pipeline):
    import time

    for index in range(40):
        pipeline.ingest_bytes(
            db=db_session,
            raw_bytes=f"Corpus growth document {index} about encryption standards.".encode(),
            filename=f"growth-{index}.txt",
            allow_duplicate=True,
        )

    start = time.perf_counter()
    hits = retriever.search(db=db_session, query="encryption standards", top_k=5)
    elapsed_ms = (time.perf_counter() - start) * 1000.0

    assert hits
    assert elapsed_ms < 1000.0
