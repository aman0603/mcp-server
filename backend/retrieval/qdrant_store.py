"""Qdrant vector store wrapper supporting local, in-memory, and server modes."""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass
from typing import Any

import numpy as np
from qdrant_client import QdrantClient
from qdrant_client.http import models as qmodels

from backend.config import Settings, get_settings


@dataclass
class ChunkPoint:
    """A chunk vector and its payload ready for Qdrant upsert."""

    chunk_id: str
    vector: list[float]
    payload: dict[str, Any]


@dataclass
class VectorHit:
    """Single vector search result from Qdrant."""

    chunk_id: str
    score: float
    payload: dict[str, Any]


class QdrantVectorStore:
    """Manages chunk embeddings and metadata filtering in Qdrant."""

    def __init__(
        self,
        collection_name: str,
        dimension: int,
        url: str | None = None,
        api_key: str | None = None,
        location: str | None = None,
        client: QdrantClient | None = None,
    ) -> None:
        self.collection_name = collection_name
        self.dimension = dimension
        if client is not None:
            self.client = client
        elif url:
            self.client = QdrantClient(url=url, api_key=api_key or None)
        else:
            loc = location or ":memory:"
            self.client = QdrantClient(location=loc)
        self._ensure_collection()

    @classmethod
    def from_settings(cls, settings: Settings | None = None) -> QdrantVectorStore:
        cfg = settings or get_settings()
        return cls(
            collection_name=cfg.qdrant_collection,
            dimension=cfg.embedding_dimension,
            url=cfg.qdrant_url,
            api_key=cfg.qdrant_api_key,
            location=cfg.qdrant_location,
        )

    def _ensure_collection(self) -> None:
        if not self.client.collection_exists(self.collection_name):
            self.client.create_collection(
                collection_name=self.collection_name,
                vectors_config=qmodels.VectorParams(
                    size=self.dimension,
                    distance=qmodels.Distance.COSINE,
                ),
            )

    def upsert_chunks(self, points: Iterable[ChunkPoint]) -> int:
        """Insert or update chunk vectors in Qdrant."""
        qpoints = [
            qmodels.PointStruct(id=p.chunk_id, vector=p.vector, payload=p.payload)
            for p in points
        ]
        if not qpoints:
            return 0
        self.client.upsert(collection_name=self.collection_name, points=qpoints)
        return len(qpoints)

    def delete_document(self, document_id: str) -> None:
        """Delete all chunk vectors belonging to a document."""
        self.client.delete(
            collection_name=self.collection_name,
            points_selector=qmodels.FilterSelector(
                filter=qmodels.Filter(
                    must=[
                        qmodels.FieldCondition(
                            key="document_id",
                            match=qmodels.MatchValue(value=document_id),
                        )
                    ]
                )
            ),
        )

    @staticmethod
    def _build_filter(filters: dict[str, Any] | None) -> qmodels.Filter | None:
        if not filters:
            return None
        must: list[Any] = []
        for key in ("author", "category", "source", "document_id", "tenant_id"):
            val = filters.get(key)
            if val:
                must.append(
                    qmodels.FieldCondition(key=key, match=qmodels.MatchValue(value=val))
                )
        if not must:
            return None
        return qmodels.Filter(must=must)

    def search(
        self,
        query_vector: np.ndarray | list[float],
        top_k: int = 10,
        filters: dict[str, Any] | None = None,
    ) -> list[VectorHit]:
        """Perform cosine similarity search over stored chunks."""
        vec = query_vector.tolist() if isinstance(query_vector, np.ndarray) else list(query_vector)
        q_filter = self._build_filter(filters)
        response = self.client.query_points(
            collection_name=self.collection_name,
            query=vec,
            query_filter=q_filter,
            limit=top_k,
            with_payload=True,
        )
        return [
            VectorHit(
                chunk_id=str(point.id),
                score=float(point.score),
                payload=dict(point.payload or {}),
            )
            for point in response.points
        ]

    def get_document_centroids(
        self, document_ids: list[str] | None = None
    ) -> dict[str, np.ndarray]:
        """Compute L2-normalized mean embedding per document from stored chunk vectors."""
        q_filter = None
        if document_ids:
            q_filter = qmodels.Filter(
                must=[
                    qmodels.FieldCondition(
                        key="document_id",
                        match=qmodels.MatchAny(any=document_ids),
                    )
                ]
            )

        grouped: dict[str, list[np.ndarray]] = {}
        offset = None
        while True:
            points, offset = self.client.scroll(
                collection_name=self.collection_name,
                scroll_filter=q_filter,
                limit=256,
                offset=offset,
                with_vectors=True,
                with_payload=True,
            )
            for pt in points:
                payload = pt.payload or {}
                doc_id = payload.get("document_id")
                if doc_id and pt.vector is not None:
                    vec = np.asarray(pt.vector, dtype=np.float32)
                    grouped.setdefault(str(doc_id), []).append(vec)
            if offset is None:
                break

        centroids: dict[str, np.ndarray] = {}
        for doc_id, vecs in grouped.items():
            mean_vec = np.mean(np.stack(vecs, axis=0), axis=0)
            norm = float(np.linalg.norm(mean_vec))
            centroids[doc_id] = (mean_vec / norm) if norm > 0 else mean_vec
        return centroids
