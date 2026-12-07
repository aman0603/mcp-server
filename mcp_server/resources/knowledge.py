"""Read-only MCP resource handlers for enterprise documents and stats."""

from __future__ import annotations

import json

from sqlalchemy import func

from backend.config import get_settings
from backend.db.models import ChunkRecord, DocumentRecord
from backend.db.session import SessionLocal, init_db
from backend.security.auth import resolve_tenant


def _tenant_id() -> str:
    return resolve_tenant(None, get_settings())


def resource_list_documents() -> str:
    """Return a JSON catalog of indexed enterprise documents."""
    init_db()
    tenant_id = _tenant_id()
    with SessionLocal() as db:
        docs = (
            db.query(DocumentRecord)
            .filter(DocumentRecord.tenant_id == tenant_id)
            .order_by(DocumentRecord.created_at.desc())
            .limit(100)
            .all()
        )
        payload = [
            {
                "id": d.id,
                "filename": d.filename,
                "title": d.title,
                "author": d.author,
                "category": d.category,
                "source": d.source,
                "chunk_count": d.chunk_count,
                "status": d.status,
                "uri": f"knowledge://documents/{d.id}",
            }
            for d in docs
        ]
    return json.dumps({"count": len(payload), "documents": payload}, indent=2)


def resource_document_detail(document_id: str) -> str:
    """Return metadata and full reconstructed text for a specific document."""
    init_db()
    tenant_id = _tenant_id()
    with SessionLocal() as db:
        doc = (
            db.query(DocumentRecord)
            .filter(
                DocumentRecord.id == document_id,
                DocumentRecord.tenant_id == tenant_id,
            )
            .first()
        )
        if doc is None:
            return json.dumps({"error": f"Document '{document_id}' not found"})

        chunks = (
            db.query(ChunkRecord)
            .filter(ChunkRecord.document_id == doc.id)
            .order_by(ChunkRecord.chunk_index.asc())
            .all()
        )
        return json.dumps(
            {
                "id": doc.id,
                "filename": doc.filename,
                "file_type": doc.file_type,
                "title": doc.title,
                "author": doc.author,
                "category": doc.category,
                "source": doc.source,
                "status": doc.status,
                "chunk_count": doc.chunk_count,
                "chunks": [{"index": c.chunk_index, "text": c.text} for c in chunks],
            },
            indent=2,
        )


def resource_stats() -> str:
    """Return aggregate counts of documents, chunks, and categories."""
    init_db()
    tenant_id = _tenant_id()
    with SessionLocal() as db:
        doc_count = (
            db.query(func.count(DocumentRecord.id))
            .filter(DocumentRecord.tenant_id == tenant_id)
            .scalar()
            or 0
        )
        chunk_count = (
            db.query(func.count(ChunkRecord.id))
            .join(DocumentRecord, ChunkRecord.document_id == DocumentRecord.id)
            .filter(DocumentRecord.tenant_id == tenant_id)
            .scalar()
            or 0
        )
        categories = (
            db.query(DocumentRecord.category, func.count(DocumentRecord.id))
            .filter(DocumentRecord.tenant_id == tenant_id)
            .group_by(DocumentRecord.category)
            .all()
        )
        return json.dumps(
            {
                "tenant_id": tenant_id,
                "total_documents": int(doc_count),
                "total_chunks": int(chunk_count),
                "categories": {cat or "Uncategorized": int(cnt) for cat, cnt in categories},
            },
            indent=2,
        )
