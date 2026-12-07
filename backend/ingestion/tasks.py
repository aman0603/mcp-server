"""Celery application and background ingestion task."""

from __future__ import annotations

import base64
from typing import Any

from celery import Celery

from backend.config import get_settings
from backend.db.session import SessionLocal, init_db
from backend.embeddings.provider import get_embedding_provider
from backend.ingestion.pipeline import IngestionPipeline
from backend.retrieval.qdrant_store import QdrantVectorStore

_settings = get_settings()

celery_app = Celery(
    "enterprise_knowledge",
    broker=_settings.celery_broker_url,
    backend=_settings.celery_result_backend,
)


@celery_app.task(name="ingest_document_task")
def ingest_document_task(
    raw_bytes_b64: str,
    filename: str,
    author: str | None = None,
    category: str | None = None,
    source: str | None = None,
    title: str | None = None,
    metadata: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Asynchronously extract, chunk, embed, and index a document."""
    init_db()
    raw_bytes = base64.b64decode(raw_bytes_b64.encode("ascii"))
    settings = get_settings()
    pipeline = IngestionPipeline(
        vector_store=QdrantVectorStore.from_settings(settings),
        embedder=get_embedding_provider(settings),
        settings=settings,
    )
    with SessionLocal() as db:
        result = pipeline.ingest_bytes(
            db=db,
            raw_bytes=raw_bytes,
            filename=filename,
            author=author,
            category=category,
            source=source,
            title=title,
            metadata=metadata,
        )
        return {
            "document_id": result.document.id,
            "filename": result.document.filename,
            "status": result.document.status,
            "chunk_count": result.document.chunk_count,
        }
