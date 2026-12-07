"""Exact and near-duplicate document detection."""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass

import numpy as np
from sqlalchemy.orm import Session

from backend.db.models import DocumentRecord
from backend.retrieval.qdrant_store import QdrantVectorStore


@dataclass
class DuplicatePair:
    """Pair of exact or near-duplicate documents."""

    doc_a_id: str
    doc_a_filename: str
    doc_b_id: str
    doc_b_filename: str
    similarity: float
    duplicate_type: str  # "exact" | "near_duplicate"


@dataclass
class DuplicateGroup:
    """Summary of all detected duplicate pairs."""

    exact_duplicates: list[DuplicatePair]
    near_duplicates: list[DuplicatePair]


def detect_duplicates(
    db: Session,
    vector_store: QdrantVectorStore,
    similarity_threshold: float = 0.92,
    tenant_id: str | None = None,
) -> DuplicateGroup:
    """Detect exact (SHA-256) and near-duplicate (cosine similarity) documents."""
    docs: list[DocumentRecord] = (
        db.query(DocumentRecord).filter(DocumentRecord.status == "indexed").all()
    )
    if tenant_id:
        docs = [d for d in docs if d.tenant_id == tenant_id]
    doc_map: dict[str, DocumentRecord] = {d.id: d for d in docs}

    exact_pairs: list[DuplicatePair] = []
    seen_exact: set[tuple[str, str]] = set()

    by_hash: dict[str, list[DocumentRecord]] = defaultdict(list)
    for d in docs:
        by_hash[d.content_hash].append(d)

    for group in by_hash.values():
        if len(group) < 2:
            continue
        for i in range(len(group)):
            for j in range(i + 1, len(group)):
                a, b = group[i], group[j]
                key = tuple(sorted((a.id, b.id)))
                seen_exact.add((key[0], key[1]))
                exact_pairs.append(
                    DuplicatePair(
                        doc_a_id=a.id,
                        doc_a_filename=a.filename,
                        doc_b_id=b.id,
                        doc_b_filename=b.filename,
                        similarity=1.0,
                        duplicate_type="exact",
                    )
                )

    centroids = vector_store.get_document_centroids(list(doc_map.keys()))
    doc_ids = sorted(centroids.keys())
    near_pairs: list[DuplicatePair] = []

    for i in range(len(doc_ids)):
        for j in range(i + 1, len(doc_ids)):
            id_a, id_b = doc_ids[i], doc_ids[j]
            key = (min(id_a, id_b), max(id_a, id_b))
            if key in seen_exact:
                continue
            sim = float(np.dot(centroids[id_a], centroids[id_b]))
            if sim >= similarity_threshold:
                near_pairs.append(
                    DuplicatePair(
                        doc_a_id=id_a,
                        doc_a_filename=doc_map[id_a].filename,
                        doc_b_id=id_b,
                        doc_b_filename=doc_map[id_b].filename,
                        similarity=round(sim, 4),
                        duplicate_type="near_duplicate",
                    )
                )

    near_pairs.sort(key=lambda p: p.similarity, reverse=True)
    return DuplicateGroup(exact_duplicates=exact_pairs, near_duplicates=near_pairs)
