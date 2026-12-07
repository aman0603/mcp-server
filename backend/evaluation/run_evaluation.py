"""Unified evaluation runner: retrieval, NLP, RAG, duplicates, citations, system.

Every measurement records the exact configuration that produced it (embedding
model, chunking, retrieval weights, reranker, dataset version and environment)
so results can be compared across runs without ambiguity.
"""

from __future__ import annotations

import json
import random
import statistics
import time
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import StaticPool

from backend.classification.classifier import DocumentClassifier
from backend.clustering.clusterer import _cluster_labels
from backend.config import Settings
from backend.db.models import Base
from backend.embeddings.provider import EmbeddingProvider, get_embedding_provider
from backend.evaluation.config import BenchmarkConfig
from backend.evaluation.datasets_manifest import verify_datasets
from backend.evaluation.evaluators.citation_evaluator import (
    AbstentionCase,
    CitationCase,
    evaluate_abstention,
    evaluate_citations,
)
from backend.evaluation.evaluators.duplicates_evaluator import (
    DuplicateCase,
    evaluate_duplicate_detection,
)
from backend.evaluation.evaluators.mcp_evaluator import (
    ToolCallScenario,
    evaluate_system_performance,
)
from backend.evaluation.evaluators.rag_evaluator import RAGCase, evaluate_rag
from backend.evaluation.evaluators.retrieval_evaluator import (
    RetrievalCase,
    evaluate_retrieval_strategies,
)
from backend.evaluation.metrics.classification import compute_classification_metrics
from backend.evaluation.metrics.clustering import compute_clustering_metrics
from backend.evaluation.metrics.similarity import compute_similarity_metrics
from backend.evaluation.rerankers import build_reranker
from backend.extraction.extractors import extract_document
from backend.ingestion.pipeline import IngestionPipeline
from backend.nlp.rag import KnowledgeRAG
from backend.nlp.similarity import find_similar_documents
from backend.retrieval.hybrid import HybridRetriever
from backend.retrieval.qdrant_store import QdrantVectorStore

EVAL_ROOT = Path(__file__).resolve().parent
DATASETS_DIR = EVAL_ROOT / "datasets"
REPORTS_DIR = EVAL_ROOT / "reports"
RUNS_DIR = REPORTS_DIR / "runs"

REGRESSION_CHECKS = [
    ("retrieval.hybrid.precision_at_k", ("retrieval", "strategies", "hybrid", "precision_at_k")),
    ("retrieval.hybrid.recall_at_k", ("retrieval", "strategies", "hybrid", "recall_at_k")),
    ("retrieval.hybrid.mrr", ("retrieval", "strategies", "hybrid", "mrr")),
    ("retrieval.reranked.ndcg_at_k", ("retrieval", "reranked", "ndcg_at_k")),
    ("nlp.classification.macro_f1", ("nlp", "classification", "macro_f1")),
    ("nlp.similarity.spearman", ("nlp", "similarity", "spearman_correlation")),
    ("nlp.duplicates.pair_f1", ("nlp", "duplicates", "pair_f1")),
    ("rag.faithfulness", ("rag", "faithfulness")),
    ("rag.citation_accuracy", ("rag", "citation_accuracy")),
    ("rag.citations.citation_precision", ("rag", "citations", "citation_precision")),
    ("rag.abstention.abstention_accuracy", ("rag", "abstention", "abstention_accuracy")),
]


def _load_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def _get(d: dict[str, Any], path: tuple[str, ...]) -> float | None:
    cur: Any = d
    for key in path:
        if not isinstance(cur, dict) or key not in cur:
            return None
        cur = cur[key]
    return float(cur) if isinstance(cur, (int, float)) else None


def _detect_regressions(
    current: dict[str, Any], previous: dict[str, Any] | None, tolerance: float = 0.02
) -> list[dict[str, Any]]:
    """Compare a report against a previous one and list metric regressions."""
    if not previous:
        return []

    regressions: list[dict[str, Any]] = []
    for name, path in REGRESSION_CHECKS:
        prev_val = _get(previous, path)
        curr_val = _get(current, path)
        if prev_val is not None and curr_val is not None and curr_val < prev_val - tolerance:
            regressions.append(
                {
                    "metric": name,
                    "previous": prev_val,
                    "current": curr_val,
                    "delta": round(curr_val - prev_val, 4),
                }
            )
    return regressions


def _median_of_runs(reports: list[dict[str, Any]]) -> dict[str, Any]:
    """Merge repeated runs: deterministic quality metrics from the first run, latency medians."""
    if not reports:
        return {}
    if len(reports) == 1:
        return reports[0]

    merged = json.loads(json.dumps(reports[0]))
    latency_keys = ["p50_latency_ms", "p95_latency_ms", "p99_latency_ms", "throughput_rps"]
    for key in latency_keys:
        values = [
            report["system"][key]
            for report in reports
            if key in report.get("system", {})
        ]
        if values:
            merged["system"][key] = round(statistics.median(values), 4)
    throughput = [
        report["system"]["indexing_throughput_docs_per_min"]
        for report in reports
        if "indexing_throughput_docs_per_min" in report.get("system", {})
    ]
    if throughput:
        merged["system"]["indexing_throughput_docs_per_min"] = round(
            statistics.median(throughput), 4
        )
    merged["system"]["repeat_count"] = len(reports)
    return merged


def _ingest_corpus(
    pipeline: IngestionPipeline,
    db,
    corpus_rows: list[dict[str, Any]],
    tenant_id: str = "default",
) -> dict[str, str]:
    logical_to_uuid: dict[str, str] = {}
    for row in corpus_rows:
        res = pipeline.ingest_bytes(
            db=db,
            raw_bytes=row["text"].encode("utf-8"),
            filename=row["filename"],
            category=row.get("category"),
            allow_duplicate=True,
            tenant_id=tenant_id,
        )
        logical_to_uuid[row["doc_id"]] = res.document.id
    return logical_to_uuid


def _build_environment(config: BenchmarkConfig, cfg: Settings) -> dict[str, Any]:
    from backend.evaluation.datasets_manifest import manifest_version

    return {
        "embedding_provider": config.embedding_provider,
        "embedding_model": config.embedding_model,
        "embedding_dimension": config.embedding_dimension,
        "chunk_size": config.chunk_size,
        "chunk_overlap": config.chunk_overlap,
        "retrieval_mode": config.retrieval_mode,
        "vector_weight": config.vector_weight,
        "bm25_weight": config.bm25_weight,
        "rrf_k": config.rrf_k,
        "reranker": config.reranker,
        "top_k": config.top_k,
        "duplicate_threshold": config.duplicate_threshold,
        "abstention_min_overlap": config.abstention_min_overlap,
        "min_cluster_size": config.min_cluster_size,
        "seed": config.seed,
        "llm_provider": cfg.llm_provider,
        "openai_model": cfg.openai_model,
        "dataset_version": manifest_version(),
    }


def _search_scenario(retriever: HybridRetriever, db, query: str):
    """Return a callable that runs one fixed search query."""

    def _search():
        return retriever.search(db=db, query=query, top_k=5)

    return _search


def _rag_scenario(rag_engine: KnowledgeRAG, db, query: str):
    """Return a callable that asks one fixed RAG question."""

    def _ask():
        return rag_engine.ask(db=db, query=query, top_k=3)

    return _ask


def _run_single(config: BenchmarkConfig, cfg: Settings, emb: EmbeddingProvider) -> dict[str, Any]:
    random.seed(config.seed)
    np.random.seed(config.seed)

    engine = create_engine(
        "sqlite:///:memory:",
        connect_args={"check_same_thread": False},
        poolclass=StaticPool,
        future=True,
    )
    Base.metadata.create_all(bind=engine)
    EvalSession = sessionmaker(bind=engine, autoflush=False, autocommit=False, expire_on_commit=False)

    vector_store = QdrantVectorStore(
        collection_name="eval_chunks",
        dimension=emb.dimension,
        location=":memory:",
    )
    pipeline = IngestionPipeline(vector_store=vector_store, embedder=emb, settings=cfg)
    retriever = HybridRetriever(
        vector_store=vector_store,
        embedder=emb,
        vector_weight=config.vector_weight,
        bm25_weight=config.bm25_weight,
        rrf_k=config.rrf_k,
    )
    rag_engine = KnowledgeRAG(retriever=retriever, settings=cfg)

    def _ds(name: str) -> Path:
        custom = Path(config.datasets_dir) / name if config.datasets_dir else None
        return custom if custom and custom.exists() else DATASETS_DIR / name

    cats_file = _ds("categories.json")  # optional custom labels for non-enterprise datasets
    classifier = DocumentClassifier(
        embedder=emb,
        categories=json.loads(cats_file.read_text(encoding="utf-8")) if cats_file.exists() else None,
    )
    reranker = build_reranker(config.reranker, emb)

    corpus_rows = _load_jsonl(_ds("corpus.jsonl"))
    retrieval_rows = _load_jsonl(_ds("retrieval.jsonl"))
    similarity_rows = _load_jsonl(_ds("similarity.jsonl"))
    classification_rows = _load_jsonl(_ds("classification.jsonl"))
    rag_rows = _load_jsonl(_ds("rag_questions.jsonl"))
    citation_rows = _load_jsonl(_ds("citations.jsonl"))
    abstention_rows = _load_jsonl(_ds("abstention.jsonl"))
    duplicate_corpus_rows = _load_jsonl(_ds("duplicate_corpus.jsonl"))
    duplicate_rows = _load_jsonl(_ds("duplicates.jsonl"))

    with EvalSession() as db:
        t_ingest_start = time.perf_counter()
        logical_to_uuid = _ingest_corpus(pipeline, db, corpus_rows)
        ingest_elapsed = max(1e-6, time.perf_counter() - t_ingest_start)
        docs_per_min = round(len(corpus_rows) / ingest_elapsed * 60.0, 2)

        retrieval_cases = [
            RetrievalCase(
                query=r["query"],
                expected_doc_ids=[
                    logical_to_uuid[did] for did in r["relevant_doc_ids"] if did in logical_to_uuid
                ],
            )
            for r in retrieval_rows
        ]
        retrieval_report = evaluate_retrieval_strategies(
            db=db, retriever=retriever, cases=retrieval_cases, k=config.top_k
        )

        reranked_summary = _evaluate_reranked(
            db=db,
            retriever=retriever,
            reranker=reranker,
            cases=retrieval_cases,
            mode=config.retrieval_mode,
            k=config.top_k,
        )

        centroids = vector_store.get_document_centroids(list(logical_to_uuid.values()))
        pred_sims: list[float] = []
        human_sims: list[float] = []
        for pair in similarity_rows:
            ua = logical_to_uuid[pair["doc_a_id"]]
            ub = logical_to_uuid[pair["doc_b_id"]]
            pred_sims.append(float(np.dot(centroids[ua], centroids[ub])))
            human_sims.append(float(pair["human_score"]))
        similarity_metrics = compute_similarity_metrics(pred_sims, human_sims, k=config.top_k)

        y_true: list[str] = []
        y_pred: list[str] = []
        corpus_by_logical = {row["doc_id"]: row for row in corpus_rows}
        for crow in classification_rows:
            doc_text = corpus_by_logical[crow["doc_id"]]["text"]
            pred = classifier.classify_text(doc_text)
            y_true.append(crow["expected_category"])
            y_pred.append(pred.predicted_category)
        classification_metrics = compute_classification_metrics(y_true, y_pred)

        ordered_logical = [row["doc_id"] for row in corpus_rows]
        emb_matrix = np.stack([centroids[logical_to_uuid[did]] for did in ordered_logical], axis=0)
        true_clusters = [corpus_by_logical[did]["cluster"] for did in ordered_logical]
        pred_cluster_labels = _cluster_labels(emb_matrix, config.min_cluster_size).tolist()
        clustering_metrics = compute_clustering_metrics(
            embeddings=emb_matrix,
            predicted_labels=pred_cluster_labels,
            true_labels=true_clusters,
        )

        duplicate_mapping = _ingest_corpus(pipeline, db, duplicate_corpus_rows)
        duplicate_cases = [
            DuplicateCase(
                doc_a_id=r["doc_a_id"],
                doc_b_id=r["doc_b_id"],
                expected_relation=r["expected_relation"],
            )
            for r in duplicate_rows
        ]
        duplicates_report = evaluate_duplicate_detection(
            db=db,
            vector_store=vector_store,
            cases=duplicate_cases,
            logical_to_uuid=duplicate_mapping,
            similarity_threshold=config.duplicate_threshold,
        )

        rag_cases = [
            RAGCase(
                query=r["query"],
                expected_answer=r["expected_answer"],
                expected_doc_ids=[
                    logical_to_uuid[did] for did in r.get("expected_doc_ids", []) if did in logical_to_uuid
                ],
            )
            for r in rag_rows
        ]
        rag_report = evaluate_rag(db=db, rag_engine=rag_engine, cases=rag_cases, top_k=config.top_k)

        citation_cases = [
            CitationCase(
                claim_id=r["claim_id"],
                query=r["query"],
                claim=r["claim"],
                expected_doc_ids=[
                    logical_to_uuid[did] for did in r.get("expected_doc_ids", []) if did in logical_to_uuid
                ],
                supported=bool(r.get("supported", True)),
            )
            for r in citation_rows
        ]
        citations_report = evaluate_citations(
            db=db, rag_engine=rag_engine, cases=citation_cases, top_k=config.top_k
        )

        abstention_cases = [
            AbstentionCase(
                query=r["query"],
                answerable=bool(r.get("answerable", True)),
                expected_doc_ids=[
                    logical_to_uuid[did] for did in r.get("expected_doc_ids", []) if did in logical_to_uuid
                ],
            )
            for r in abstention_rows
        ]
        abstention_report = evaluate_abstention(
            db=db, rag_engine=rag_engine, cases=abstention_cases, top_k=config.top_k
        )

        scenarios: list[ToolCallScenario] = [
            ToolCallScenario(
                name=f"search_{idx}",
                fn=_search_scenario(retriever, db, str(r["query"])),
            )
            for idx, r in enumerate(retrieval_rows)
        ]
        scenarios.extend(
            [
                ToolCallScenario(
                    name="rag_sample",
                    fn=_rag_scenario(rag_engine, db, str(rag_rows[0]["query"])),
                ),
                ToolCallScenario(
                    name="edge_missing_doc",
                    fn=lambda: find_similar_documents(
                        db=db, vector_store=vector_store, document_id="non-existent"
                    ),
                    expect_error=True,
                ),
                ToolCallScenario(
                    name="edge_unsupported_file",
                    fn=lambda: extract_document(b"raw", "malware.exe"),
                    expect_error=True,
                ),
            ]
        )
        system_report = evaluate_system_performance(scenarios)

    return {
        "retrieval": {
            **asdict(retrieval_report),
            "reranked": reranked_summary,
        },
        "nlp": {
            "similarity": similarity_metrics,
            "classification": classification_metrics,
            "clustering": clustering_metrics,
            "duplicates": asdict(duplicates_report),
        },
        "rag": {
            **asdict(rag_report),
            "citations": asdict(citations_report),
            "abstention": asdict(abstention_report),
        },
        "system": {
            **asdict(system_report),
            "indexing_throughput_docs_per_min": docs_per_min,
        },
    }


def _evaluate_reranked(
    db,
    retriever: HybridRetriever,
    reranker,
    cases: list[RetrievalCase],
    mode: str,
    k: int,
) -> dict[str, Any]:
    """Evaluate the configured retrieval mode after applying the reranker."""
    from backend.evaluation.metrics.retrieval import evaluate_retrieval_query

    if not cases:
        return {"num_cases": 0, "precision_at_k": 0.0, "recall_at_k": 0.0, "mrr": 0.0, "ndcg_at_k": 0.0}

    metrics: list[dict[str, float]] = []
    for case in cases:
        hits = retriever.search(db=db, query=case.query, top_k=max(k * 2, 10), mode=mode)
        reranked = reranker.rerank(case.query, hits, k)
        seen = set()
        doc_ids: list[str] = []
        for hit in reranked:
            if hit.document_id not in seen:
                seen.add(hit.document_id)
                doc_ids.append(hit.document_id)
        metrics.append(evaluate_retrieval_query(doc_ids, case.expected_doc_ids, k=k))

    n = len(metrics)
    return {
        "num_cases": n,
        "mode": mode,
        "reranker": reranker.name,
        "precision_at_k": round(sum(m["precision_at_k"] for m in metrics) / n, 4),
        "recall_at_k": round(sum(m["recall_at_k"] for m in metrics) / n, 4),
        "f1_at_k": round(sum(m["f1_at_k"] for m in metrics) / n, 4),
        "mrr": round(sum(m["reciprocal_rank"] for m in metrics) / n, 4),
        "ndcg_at_k": round(sum(m["ndcg_at_k"] for m in metrics) / n, 4),
        "hit_rate_at_k": round(sum(m["hit_rate_at_k"] for m in metrics) / n, 4),
    }


def run_benchmark(
    config: BenchmarkConfig | None = None,
    repeat: int = 1,
    save_report: bool = True,
    verify_dataset_integrity: bool = True,
) -> dict[str, Any]:
    """Run the benchmark suite for a configuration, optionally repeated for latency medians."""
    cfg_bench = config or BenchmarkConfig()
    if verify_dataset_integrity:
        verify_datasets(raise_on_mismatch=True)

    settings = cfg_bench.to_settings()
    embedder = get_embedding_provider(settings)

    runs = [_run_single(cfg_bench, settings, embedder) for _ in range(max(1, repeat))]
    merged = _median_of_runs(runs)

    report: dict[str, Any] = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "label": cfg_bench.label,
        "config": _build_environment(cfg_bench, settings),
        "notes": cfg_bench.notes,
        **merged,
    }

    if save_report:
        REPORTS_DIR.mkdir(parents=True, exist_ok=True)
        RUNS_DIR.mkdir(parents=True, exist_ok=True)
        run_path = RUNS_DIR / f"{cfg_bench.label}.json"
        run_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
        report["run_file"] = str(run_path)

        latest_path = REPORTS_DIR / "latest.json"
        previous_report: dict[str, Any] | None = None
        if latest_path.exists():
            previous_report = json.loads(latest_path.read_text(encoding="utf-8"))
        report["regressions"] = _detect_regressions(report, previous_report)
        report["has_previous_benchmark"] = previous_report is not None
        latest_path.write_text(json.dumps(report, indent=2), encoding="utf-8")

        history_path = REPORTS_DIR / "history.jsonl"
        with history_path.open("a", encoding="utf-8") as hf:
            hf.write(
                json.dumps(
                    {
                        "timestamp": report["timestamp"],
                        "label": cfg_bench.label,
                        "embedding_provider": cfg_bench.embedding_provider,
                        "embedding_model": cfg_bench.embedding_model,
                        "chunk_size": cfg_bench.chunk_size,
                        "chunk_overlap": cfg_bench.chunk_overlap,
                        "retrieval_mode": cfg_bench.retrieval_mode,
                        "reranker": cfg_bench.reranker,
                        "hybrid_p_at_k": report["retrieval"]["strategies"]["hybrid"]["precision_at_k"],
                        "hybrid_r_at_k": report["retrieval"]["strategies"]["hybrid"]["recall_at_k"],
                        "hybrid_ndcg": report["retrieval"]["strategies"]["hybrid"]["ndcg_at_k"],
                        "reranked_ndcg": report["retrieval"]["reranked"]["ndcg_at_k"],
                        "macro_f1": report["nlp"]["classification"]["macro_f1"],
                        "duplicate_f1": report["nlp"]["duplicates"]["pair_f1"],
                        "faithfulness": report["rag"]["faithfulness"],
                        "citation_precision": report["rag"]["citations"]["citation_precision"],
                        "abstention_accuracy": report["rag"]["abstention"]["abstention_accuracy"],
                        "p95_latency_ms": report["system"]["p95_latency_ms"],
                        "indexing_docs_per_min": report["system"]["indexing_throughput_docs_per_min"],
                    }
                )
                + "\n"
            )

    return report


def run_full_evaluation(
    settings: Settings | None = None,
    embedder: EmbeddingProvider | None = None,
    top_k: int = 5,
    save_report: bool = True,
) -> dict[str, Any]:
    """Backwards compatible entrypoint used by the REST API."""
    cfg = settings or BenchmarkConfig().to_settings()
    config = BenchmarkConfig(
        label="api-run",
        embedding_provider=cfg.embedding_provider,
        embedding_model=cfg.embedding_model,
        embedding_dimension=cfg.embedding_dimension,
        chunk_size=cfg.chunk_size,
        chunk_overlap=cfg.chunk_overlap,
        vector_weight=cfg.hybrid_vector_weight,
        bm25_weight=cfg.hybrid_bm25_weight,
        duplicate_threshold=cfg.duplicate_similarity_threshold,
        min_cluster_size=cfg.min_cluster_size,
        abstention_min_overlap=cfg.rag_abstention_min_overlap,
        top_k=top_k,
        llm_provider=cfg.llm_provider,
        openai_model=cfg.openai_model,
    )
    return run_benchmark(config=config, save_report=save_report)


if __name__ == "__main__":
    output = run_benchmark()
    print(json.dumps(output, indent=2))
