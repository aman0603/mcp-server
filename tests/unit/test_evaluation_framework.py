"""Unit tests for rerankers, benchmark configuration, comparison and quality gates."""

from __future__ import annotations

import pytest

from backend.embeddings.provider import HashingEmbeddingProvider
from backend.evaluation.comparison import compare_reports, format_markdown_table
from backend.evaluation.config import BenchmarkConfig
from backend.evaluation.datasets_manifest import load_manifest, verify_datasets
from backend.evaluation.rerankers import (
    EmbeddingReranker,
    LexicalOverlapReranker,
    NoReranker,
    build_reranker,
)
from backend.evaluation.thresholds import evaluate_gates, load_thresholds
from backend.retrieval.hybrid import SearchHit


def _hit(text: str, chunk_id: str = "c1", score: float = 1.0) -> SearchHit:
    return SearchHit(
        chunk_id=chunk_id,
        document_id="doc-1",
        filename="a.txt",
        title=None,
        author=None,
        category=None,
        source=None,
        chunk_index=0,
        text=text,
        score=score,
    )


def test_no_reranker_preserves_order():
    hits = [_hit("first", "c1"), _hit("second", "c2")]

    result = NoReranker().rerank("query", hits, top_k=2)

    assert [hit.chunk_id for hit in result] == ["c1", "c2"]


def test_lexical_reranker_promotes_matching_text():
    hits = [
        _hit("quarterly revenue and expenses", "c1"),
        _hit("customer data retention policy", "c2"),
    ]

    result = LexicalOverlapReranker().rerank("customer data retention", hits, top_k=2)

    assert result[0].chunk_id == "c2"


def test_embedding_reranker_orders_by_similarity():
    embedder = HashingEmbeddingProvider(dimension=256)
    hits = [
        _hit("quarterly revenue and expenses", "c1"),
        _hit("customer data retention policy", "c2"),
    ]

    result = EmbeddingReranker(embedder).rerank("customer data retention policy", hits, top_k=2)

    assert result[0].chunk_id == "c2"


def test_reranker_respects_top_k():
    hits = [_hit("first", "c1"), _hit("second", "c2"), _hit("third", "c3")]

    result = NoReranker().rerank("query", hits, top_k=2)

    assert len(result) == 2


def test_build_reranker_by_name():
    embedder = HashingEmbeddingProvider(dimension=64)

    assert isinstance(build_reranker("none", embedder), NoReranker)
    assert isinstance(build_reranker("lexical", embedder), LexicalOverlapReranker)
    assert isinstance(build_reranker("embedding", embedder), EmbeddingReranker)


def test_build_embedding_reranker_requires_embedder():
    with pytest.raises(ValueError, match="requires an embedder"):
        build_reranker("embedding")


def test_benchmark_config_builds_settings():
    config = BenchmarkConfig(
        label="cfg",
        embedding_provider="hashing",
        embedding_dimension=128,
        chunk_size=400,
        chunk_overlap=40,
        vector_weight=0.7,
        bm25_weight=0.3,
    )

    settings = config.to_settings()

    assert settings.embedding_provider == "hashing"
    assert settings.embedding_dimension == 128
    assert settings.chunk_size == 400
    assert settings.chunk_overlap == 40
    assert settings.hybrid_vector_weight == 0.7


def test_benchmark_config_metadata_records_environment():
    metadata = BenchmarkConfig().to_metadata()

    assert metadata["embedding_model"]
    assert metadata["chunk_size"] == 800
    assert metadata["dataset_version"]
    assert metadata["python_version"]


def test_compare_reports_computes_deltas():
    baseline = {"retrieval": {"strategies": {"hybrid": {"ndcg_at_k": 0.8}}}}
    candidate = {"retrieval": {"strategies": {"hybrid": {"ndcg_at_k": 0.9}}}}

    rows = compare_reports(baseline, candidate)
    row = next(r for r in rows if r["metric"] == "retrieval.hybrid.ndcg_at_k")

    assert row["baseline"] == 0.8
    assert row["candidate"] == 0.9
    assert row["delta"] == pytest.approx(0.1)
    assert row["delta_pct"] == pytest.approx(12.5)


def test_compare_reports_marks_missing_metrics():
    rows = compare_reports({}, {})

    assert all(row["baseline"] is None for row in rows)


def test_format_markdown_table_renders_rows():
    table = format_markdown_table(
        compare_reports(
            {"retrieval": {"strategies": {"hybrid": {"ndcg_at_k": 0.8}}}},
            {"retrieval": {"strategies": {"hybrid": {"ndcg_at_k": 0.9}}}},
        )
    )

    assert "| Metric |" in table
    assert "retrieval.hybrid.ndcg_at_k" in table


def test_dataset_manifest_matches_files_on_disk():
    results = verify_datasets(raise_on_mismatch=False)

    assert results
    assert all(entry["status"] == "ok" for entry in results)


def test_dataset_manifest_declares_version_and_checksums():
    manifest = load_manifest()

    assert manifest["version"]
    for entry in manifest["datasets"].values():
        assert len(entry["sha256"]) == 64
        assert entry["records"] >= 0


def test_thresholds_are_configured_with_directions():
    thresholds = load_thresholds()

    assert thresholds["gates"]
    for gate in thresholds["gates"]:
        assert gate["direction"] in ("gte", "lte")
        assert isinstance(gate["value"], (int, float))


def test_evaluate_gates_reports_missing_metrics():
    result = evaluate_gates({})

    assert result["all_passed"] is False
    assert result["failed_gates"] > 0
    assert any(entry["reason"] == "metric missing from report" for entry in result["results"])


def test_evaluate_gates_passes_when_thresholds_met():
    thresholds = load_thresholds()
    report = {}
    for gate in thresholds["gates"]:
        current = report
        for key in gate["path"][:-1]:
            current = current.setdefault(key, {})
        current[gate["path"][-1]] = gate["value"]

    result = evaluate_gates(report)

    assert result["all_passed"] is True
    assert result["failed_gates"] == 0


@pytest.mark.unit
def test_datasets_dir_overrides_per_file_and_falls_back(tmp_path):
    from backend.evaluation.run_evaluation import run_benchmark

    # custom dir holds only an (empty-retrieval) override; every other file must come from datasets/
    (tmp_path / "retrieval.jsonl").write_text(
        '{"query": "data retention policy", "relevant_doc_ids": ["DOC-01"]}\n', encoding="utf-8"
    )
    report = run_benchmark(BenchmarkConfig(label="ds-override", datasets_dir=str(tmp_path)), save_report=False)
    assert report["retrieval"]["strategies"]["hybrid"]["num_cases"] == 1
    assert report["rag"]["num_cases"] > 1  # fell back to the default rag_questions.jsonl
