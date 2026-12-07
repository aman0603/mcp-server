"""End-to-end document ingestion: extract, chunk, embed, and index."""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from typing import Any
from uuid import uuid4

from sqlalchemy.orm import Session

from backend.chunking.chunker import chunk_text
from backend.config import Settings, get_settings
from backend.db.models import ChunkRecord, DocumentRecord
from backend.embeddings.provider import EmbeddingProvider
from backend.extraction.extractors import extract_document
from backend.retrieval.qdrant_store import ChunkPoint, QdrantVectorStore


class PayloadTooLargeError(ValueError):
    """Raised when an uploaded document exceeds the configured size limit."""


def compute_content_hash(raw_bytes: bytes) -> str:
    """Compute SHA-256 hex digest of raw document bytes."""
    return hashlib.sha256(raw_bytes).hexdigest()


@dataclass
class IngestionResult:
    """Summary of an ingested document."""

    document: DocumentRecord
    is_exact_duplicate: bool
    duplicate_of_id: str | None = None


class IngestionPipeline:
    """Coordinates document extraction, chunking, embedding, and dual storage."""

    def __init__(
        self,
        vector_store: QdrantVectorStore,
        embedder: EmbeddingProvider,
        settings: Settings | None = None,
    ) -> None:
        self.vector_store = vector_store
        self.embedder = embedder
        self.settings = settings or get_settings()

    def ingest_bytes(
        self,
        db: Session,
        raw_bytes: bytes,
        filename: str,
        author: str | None = None,
        category: str | None = None,
        source: str | None = None,
        title: str | None = None,
        metadata: dict[str, Any] | None = None,
        allow_duplicate: bool = True,
        tenant_id: str | None = None,
    ) -> IngestionResult:
        """Ingest a document from raw bytes into relational DB and Qdrant."""
        max_bytes = getattr(self.settings, "max_upload_bytes", 0) or 0
        if max_bytes and len(raw_bytes) > max_bytes:
            raise PayloadTooLargeError(
                f"Document is {len(raw_bytes)} bytes which exceeds the "
                f"{max_bytes} byte limit"
            )

        resolved_tenant = tenant_id or getattr(self.settings, "default_tenant_id", "default")
        content_hash = compute_content_hash(raw_bytes)
        existing = (
            db.query(DocumentRecord)
            .filter(
                DocumentRecord.content_hash == content_hash,
                DocumentRecord.tenant_id == resolved_tenant,
            )
            .first()
        )
        if existing is not None and not allow_duplicate:
            return IngestionResult(
                document=existing,
                is_exact_duplicate=True,
                duplicate_of_id=existing.id,
            )

        extracted = extract_document(raw_bytes, filename)
        resolved_title = title or extracted.title or filename
        resolved_author = author or extracted.author

        doc_id = str(uuid4())
        merged_meta = {**extracted.metadata, **(metadata or {})}

        doc = DocumentRecord(
            id=doc_id,
            filename=filename,
            file_type=extracted.file_type,
            content_hash=content_hash,
            tenant_id=resolved_tenant,
            title=resolved_title,
            author=resolved_author,
            category=category,
            source=source,
            char_count=len(extracted.text),
            chunk_count=0,
            status="processing",
            metadata_json=merged_meta,
        )
        db.add(doc)
        db.flush()

        try:
            chunks = chunk_text(
                extracted.text,
                chunk_size=self.settings.chunk_size,
                chunk_overlap=self.settings.chunk_overlap,
            )
            if chunks:
                vectors = self.embedder.embed_texts([c.text for c in chunks])
                qpoints: list[ChunkPoint] = []
                for chunk_obj, vec in zip(chunks, vectors, strict=True):
                    chunk_id = str(uuid4())
                    db.add(
                        ChunkRecord(
                            id=chunk_id,
                            document_id=doc.id,
                            chunk_index=chunk_obj.chunk_index,
                            text=chunk_obj.text,
                            token_count=chunk_obj.token_count,
                            start_char=chunk_obj.start_char,
                            end_char=chunk_obj.end_char,
                            metadata_json={"filename": filename},
                        )
                    )
                    qpoints.append(
                        ChunkPoint(
                            chunk_id=chunk_id,
                            vector=vec.tolist(),
                            payload={
                                "document_id": doc.id,
                                "chunk_index": chunk_obj.chunk_index,
                                "filename": filename,
                                "title": resolved_title,
                                "author": resolved_author,
                                "category": category,
                                "source": source,
                                "tenant_id": resolved_tenant,
                                "created_at": doc.created_at.isoformat()
                                if doc.created_at
                                else None,
                                "text": chunk_obj.text,
                            },
                        )
                    )
                self.vector_store.upsert_chunks(qpoints)

            doc.chunk_count = len(chunks)
            doc.status = "indexed"
            db.commit()
            db.refresh(doc)
        except Exception as exc:
            doc.status = "failed"
            doc.error_message = str(exc)
            db.commit()
            raise

        return IngestionResult(
            document=doc,
            is_exact_duplicate=existing is not None,
            duplicate_of_id=existing.id if existing else None,
        )

    def delete_document(self, db: Session, document_id: str) -> bool:
        """Delete a document and its chunks from both Qdrant and relational DB."""
        doc = db.query(DocumentRecord).filter(DocumentRecord.id == document_id).first()
        if doc is None:
            return False
        self.vector_store.delete_document(document_id)
        db.delete(doc)
        db.commit()
        return True
