"""MCP tool implementations backed by the Enterprise Knowledge Server services."""

from __future__ import annotations

import os
from dataclasses import asdict
from typing import Any

from sqlalchemy.orm import Session

from backend.classification.classifier import DocumentClassifier
from backend.config import Settings, get_settings
from backend.db.models import DocumentRecord
from backend.db.session import SessionLocal, init_db
from backend.embeddings.provider import EmbeddingProvider, get_embedding_provider
from backend.ingestion.pipeline import IngestionPipeline
from backend.nlp.duplicates import detect_duplicates
from backend.nlp.rag import KnowledgeRAG
from backend.nlp.similarity import find_similar_documents
from backend.retrieval.hybrid import HybridRetriever, SearchFilters
from backend.retrieval.qdrant_store import QdrantVectorStore


class KnowledgeService:
    """Holds the services shared by all MCP tools."""

    def __init__(self, settings: Settings | None = None) -> None:
        self.settings = settings or get_settings()
        init_db()
        self.embedder: EmbeddingProvider = get_embedding_provider(self.settings)
        self.vector_store = QdrantVectorStore.from_settings(self.settings)
        self.pipeline = IngestionPipeline(
            vector_store=self.vector_store,
            embedder=self.embedder,
            settings=self.settings,
        )
        self.retriever = HybridRetriever(
            vector_store=self.vector_store,
            embedder=self.embedder,
            vector_weight=self.settings.hybrid_vector_weight,
            bm25_weight=self.settings.hybrid_bm25_weight,
        )
        self.rag = KnowledgeRAG(retriever=self.retriever, settings=self.settings)
        self.classifier = DocumentClassifier(embedder=self.embedder)

    def session(self) -> Session:
        """Return a new database session."""
        return SessionLocal()


def _service() -> KnowledgeService:
    """Return a lazily initialised service singleton."""
    global _SERVICE
    if _SERVICE is None:
        _SERVICE = KnowledgeService()
    return _SERVICE


_SERVICE: KnowledgeService | None = None


def tool_search_documents(
    query: str,
    top_k: int = 5,
    mode: str = "hybrid",
    author: str | None = None,
    category: str | None = None,
    source: str | None = None,
) -> dict[str, Any]:
    """Search the enterprise knowledge base and return ranked chunks."""
    if not query.strip():
        raise ValueError("query must not be empty")
    if mode not in ("hybrid", "semantic", "keyword"):
        raise ValueError("mode must be one of hybrid, semantic, keyword")

    service = _service()
    filters = SearchFilters(author=author, category=category, source=source)
    with service.session() as db:
        hits = service.retriever.search(db=db, query=query, top_k=top_k, filters=filters, mode=mode)
    return {
        "query": query,
        "mode": mode,
        "total": len(hits),
        "results": [asdict(hit) for hit in hits],
    }


def tool_find_similar_documents(document_id: str, top_k: int = 5) -> dict[str, Any]:
    """Find documents semantically similar to the given document."""
    service = _service()
    with service.session() as db:
        results = find_similar_documents(
            db=db,
            vector_store=service.vector_store,
            document_id=document_id,
            top_k=top_k,
        )
    return {"document_id": document_id, "total": len(results), "results": [asdict(r) for r in results]}


def tool_cluster_documents(min_cluster_size: int = 2) -> dict[str, Any]:
    """Cluster indexed documents into semantic topic groups."""
    service = _service()
    with service.session() as db:
        result = __import__(
            "backend.clustering.clusterer", fromlist=["cluster_documents"]
        ).cluster_documents(
            db=db,
            vector_store=service.vector_store,
            min_cluster_size=min_cluster_size,
        )
    return asdict(result)


def tool_classify_document(
    text: str | None = None,
    document_id: str | None = None,
    candidate_categories: list[str] | None = None,
) -> dict[str, Any]:
    """Classify raw text or a stored document into enterprise categories."""
    if not text and not document_id:
        raise ValueError("provide either text or document_id")

    service = _service()
    with service.session() as db:
        payload = text
        if document_id:
            doc = db.query(DocumentRecord).filter(DocumentRecord.id == document_id).first()
            if doc is None:
                raise ValueError(f"Document '{document_id}' not found")
            payload = doc.title or ""
        result = service.classifier.classify_text(
            payload or "", candidate_categories=candidate_categories
        )
    return asdict(result)


def tool_detect_duplicates(similarity_threshold: float = 0.92) -> dict[str, Any]:
    """Detect exact and near-duplicate documents in the knowledge base."""
    service = _service()
    with service.session() as db:
        group = detect_duplicates(
            db=db,
            vector_store=service.vector_store,
            similarity_threshold=similarity_threshold,
        )
    return {
        "exact_duplicates": [asdict(p) for p in group.exact_duplicates],
        "near_duplicates": [asdict(p) for p in group.near_duplicates],
    }


def tool_ask_knowledge_base(
    query: str, top_k: int = 5, author: str | None = None, category: str | None = None
) -> dict[str, Any]:
    """Answer a question with grounded citations from enterprise documents."""
    if not query.strip():
        raise ValueError("query must not be empty")
    service = _service()
    filters = SearchFilters(author=author, category=category)
    with service.session() as db:
        response = service.rag.ask(db=db, query=query, top_k=top_k, filters=filters)
    return {
        "query": response.query,
        "answer": response.answer,
        "model_used": response.model_used,
        "citations": [asdict(c) for c in response.citations],
    }


def tool_get_document_metadata(document_id: str) -> dict[str, Any]:
    """Return stored metadata for a document."""
    service = _service()
    with service.session() as db:
        doc = db.query(DocumentRecord).filter(DocumentRecord.id == document_id).first()
        if doc is None:
            raise ValueError(f"Document '{document_id}' not found")
        return {
            "id": doc.id,
            "filename": doc.filename,
            "file_type": doc.file_type,
            "title": doc.title,
            "author": doc.author,
            "category": doc.category,
            "source": doc.source,
            "char_count": doc.char_count,
            "chunk_count": doc.chunk_count,
            "status": doc.status,
            "created_at": doc.created_at.isoformat() if doc.created_at else None,
        }


def tool_ingest_document(
    filename: str,
    content: str,
    author: str | None = None,
    category: str | None = None,
    source: str | None = None,
) -> dict[str, Any]:
    """Ingest a text document into the knowledge base."""
    service = _service()
    with service.session() as db:
        result = service.pipeline.ingest_bytes(
            db=db,
            raw_bytes=content.encode("utf-8"),
            filename=filename,
            author=author,
            category=category,
            source=source,
        )
    return {
        "document_id": result.document.id,
        "filename": result.document.filename,
        "status": result.document.status,
        "chunk_count": result.document.chunk_count,
        "is_exact_duplicate": result.is_exact_duplicate,
    }


def tool_list_documents(limit: int = 50) -> dict[str, Any]:
    """List recently indexed documents."""
    service = _service()
    with service.session() as db:
        docs = db.query(DocumentRecord).order_by(DocumentRecord.created_at.desc()).limit(limit).all()
        return {
            "total": len(docs),
            "documents": [
                {
                    "id": d.id,
                    "filename": d.filename,
                    "category": d.category,
                    "status": d.status,
                    "chunk_count": d.chunk_count,
                }
                for d in docs
            ],
        }


def environment_overrides() -> dict[str, str]:
    """Environment variables that configure the server process."""
    return {key: value for key, value in os.environ.items() if key.startswith(("DATABASE_", "QDRANT_", "EMBEDDING_", "LLM_", "OPENAI_", "RAG_", "CHUNK_", "HYBRID_"))}
