"""Document-level semantic similarity search."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from sqlalchemy.orm import Session

from backend.db.models import DocumentRecord
from backend.retrieval.qdrant_store import QdrantVectorStore


@dataclass
class SimilarDocument:
    """A document ranked by cosine similarity to a target document."""

    document_id: str
    filename: str
    title: str | None
    category: str | None
    author: str | None
    similarity: float


def find_similar_documents(
    db: Session,
    vector_store: QdrantVectorStore,
    document_id: str,
    top_k: int = 5,
    tenant_id: str | None = None,
) -> list[SimilarDocument]:
    """Find documents semantically similar to the given document_id."""
    docs: list[DocumentRecord] = (
        db.query(DocumentRecord).filter(DocumentRecord.status == "indexed").all()
    )
    doc_map: dict[str, DocumentRecord] = {d.id: d for d in docs}
    if tenant_id:
        doc_map = {
            doc_id: doc for doc_id, doc in doc_map.items() if doc.tenant_id == tenant_id
        }
    if document_id not in doc_map:
        raise ValueError(f"Document '{document_id}' not found or not indexed")

    centroids = vector_store.get_document_centroids(list(doc_map.keys()))
    target_vec = centroids.get(document_id)
    if target_vec is None:
        return []

    scored: list[SimilarDocument] = []
    for other_id, other_vec in centroids.items():
        if other_id == document_id:
            continue
        sim = float(np.dot(target_vec, other_vec))
        doc = doc_map[other_id]
        scored.append(
            SimilarDocument(
                document_id=other_id,
                filename=doc.filename,
                title=doc.title,
                category=doc.category,
                author=doc.author,
                similarity=round(sim, 4),
            )
        )

    scored.sort(key=lambda x: x.similarity, reverse=True)
    return scored[:top_k]
