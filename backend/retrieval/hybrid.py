"""Hybrid retriever combining Qdrant vector search and BM25 via RRF."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from sqlalchemy.orm import Session

from backend.embeddings.provider import EmbeddingProvider
from backend.retrieval.bm25_index import BM25Hit, BM25Retriever
from backend.retrieval.qdrant_store import QdrantVectorStore, VectorHit


@dataclass
class SearchFilters:
    """Metadata filters for hybrid document search."""

    author: str | None = None
    category: str | None = None
    source: str | None = None
    document_id: str | None = None
    tenant_id: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            key: value
            for key, value in {
                "author": self.author,
                "category": self.category,
                "source": self.source,
                "document_id": self.document_id,
                "tenant_id": self.tenant_id,
            }.items()
            if value
        }


@dataclass
class SearchHit:
    """Unified search result returned by HybridRetriever."""

    chunk_id: str
    document_id: str
    filename: str
    title: str | None
    author: str | None
    category: str | None
    source: str | None
    chunk_index: int
    text: str
    score: float
    vector_score: float | None = None
    bm25_score: float | None = None


class HybridRetriever:
    """Combines dense semantic search and BM25 lexical search using Reciprocal Rank Fusion."""

    def __init__(
        self,
        vector_store: QdrantVectorStore,
        embedder: EmbeddingProvider,
        bm25: BM25Retriever | None = None,
        vector_weight: float = 0.65,
        bm25_weight: float = 0.35,
        rrf_k: int = 60,
    ) -> None:
        self.vector_store = vector_store
        self.embedder = embedder
        self.bm25 = bm25 or BM25Retriever()
        self.vector_weight = vector_weight
        self.bm25_weight = bm25_weight
        self.rrf_k = rrf_k

    def search(
        self,
        db: Session,
        query: str,
        top_k: int = 10,
        filters: SearchFilters | None = None,
        mode: str = "hybrid",
    ) -> list[SearchHit]:
        """Search chunks using 'hybrid', 'semantic', or 'keyword' mode."""
        filter_dict = filters.to_dict() if filters else {}
        candidate_k = max(top_k * 3, 20)

        vec_hits: list[VectorHit] = []
        bm25_hits: list[BM25Hit] = []

        if mode in ("hybrid", "semantic"):
            query_vec = self.embedder.embed_query(query)
            vec_hits = self.vector_store.search(
                query_vector=query_vec, top_k=candidate_k, filters=filter_dict
            )

        if mode in ("hybrid", "keyword"):
            bm25_hits = self.bm25.search(
                db=db, query=query, top_k=candidate_k, filters=filter_dict
            )

        merged: dict[str, dict[str, Any]] = {}

        for rank, hit in enumerate(vec_hits, start=1):
            entry = merged.setdefault(
                hit.chunk_id,
                {"payload": hit.payload, "rrf": 0.0, "vec": None, "bm25": None},
            )
            entry["vec"] = hit.score
            w = 1.0 if mode == "semantic" else self.vector_weight
            entry["rrf"] += w / (self.rrf_k + rank)

        for rank, bm25_hit in enumerate(bm25_hits, start=1):
            entry = merged.setdefault(
                bm25_hit.chunk_id,
                {"payload": bm25_hit.payload, "rrf": 0.0, "vec": None, "bm25": None},
            )
            entry["bm25"] = bm25_hit.score
            w = 1.0 if mode == "keyword" else self.bm25_weight
            entry["rrf"] += w / (self.rrf_k + rank)

        ordered = sorted(merged.items(), key=lambda kv: kv[1]["rrf"], reverse=True)[:top_k]
        results: list[SearchHit] = []
        for chunk_id, data in ordered:
            p = data["payload"]
            results.append(
                SearchHit(
                    chunk_id=chunk_id,
                    document_id=str(p.get("document_id", "")),
                    filename=str(p.get("filename", "")),
                    title=p.get("title"),
                    author=p.get("author"),
                    category=p.get("category"),
                    source=p.get("source"),
                    chunk_index=int(p.get("chunk_index", 0)),
                    text=str(p.get("text", "")),
                    score=round(float(data["rrf"]), 6),
                    vector_score=data["vec"],
                    bm25_score=data["bm25"],
                )
            )
        return results
