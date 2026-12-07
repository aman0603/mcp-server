"""HDBSCAN document clustering with TF-IDF keyword labeling."""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass

import hdbscan
import numpy as np
from sklearn.cluster import AgglomerativeClustering
from sklearn.feature_extraction.text import TfidfVectorizer
from sqlalchemy.orm import Session

from backend.db.models import ChunkRecord, DocumentRecord
from backend.retrieval.qdrant_store import QdrantVectorStore

SMALL_CORPUS_THRESHOLD = 10


@dataclass
class ClusteredDocument:
    """A document assigned to a cluster."""

    document_id: str
    filename: str
    title: str | None
    category: str | None


@dataclass
class ClusterInfo:
    """A semantic cluster of documents and its topic keywords."""

    cluster_id: int
    label: str
    keywords: list[str]
    documents: list[ClusteredDocument]


@dataclass
class ClusteringResult:
    """Full clustering output including unclustered noise documents."""

    clusters: list[ClusterInfo]
    noise_documents: list[ClusteredDocument]
    total_documents: int


def _extract_cluster_keywords(texts: list[str], top_n: int = 5) -> list[str]:
    if not texts or all(not t.strip() for t in texts):
        return []
    try:
        vectorizer = TfidfVectorizer(
            stop_words="english",
            max_features=500,
            ngram_range=(1, 2),
        )
        matrix = vectorizer.fit_transform(texts)
        mean_scores = np.asarray(matrix.mean(axis=0)).ravel()
        terms = vectorizer.get_feature_names_out()
        top_indices = mean_scores.argsort()[::-1][:top_n]
        return [str(terms[i]) for i in top_indices if mean_scores[i] > 0]
    except ValueError:
        return []


def _fallback_cluster_labels(matrix: np.ndarray) -> np.ndarray:
    """Agglomerative fallback used when HDBSCAN cannot form stable clusters.

    HDBSCAN needs a reasonably sized corpus to estimate cluster stability and
    labels every point as noise on tiny collections. The number of clusters is
    derived from the corpus size with a square-root heuristic.
    """
    n = matrix.shape[0]
    n_clusters = max(2, min(n - 1, round(n**0.5))) if n > 2 else 1
    if n_clusters <= 1:
        return np.zeros(n, dtype=int)
    model = AgglomerativeClustering(n_clusters=n_clusters, linkage="ward")
    return model.fit_predict(matrix)


def _cluster_labels(matrix: np.ndarray, min_cluster_size: int) -> np.ndarray:
    """Return cluster labels, falling back to agglomerative clustering for tiny corpora."""
    n = matrix.shape[0]
    if n < SMALL_CORPUS_THRESHOLD:
        return _fallback_cluster_labels(matrix)

    clusterer = hdbscan.HDBSCAN(
        min_cluster_size=min_cluster_size,
        min_samples=1,
        metric="euclidean",
    )
    labels = clusterer.fit_predict(matrix)
    if np.all(labels == -1):
        return _fallback_cluster_labels(matrix)
    return labels


def cluster_documents(
    db: Session,
    vector_store: QdrantVectorStore,
    min_cluster_size: int = 2,
    tenant_id: str | None = None,
) -> ClusteringResult:
    """Group indexed documents into semantic clusters using HDBSCAN."""
    docs: list[DocumentRecord] = (
        db.query(DocumentRecord).filter(DocumentRecord.status == "indexed").all()
    )
    if tenant_id:
        docs = [d for d in docs if d.tenant_id == tenant_id]
    if not docs:
        return ClusteringResult(clusters=[], noise_documents=[], total_documents=0)

    doc_map = {d.id: d for d in docs}
    centroids = vector_store.get_document_centroids(list(doc_map.keys()))
    valid_ids = [doc_id for doc_id in doc_map if doc_id in centroids]

    if not valid_ids:
        return ClusteringResult(clusters=[], noise_documents=[], total_documents=len(docs))

    if len(valid_ids) < max(2, min_cluster_size):
        noise = [
            ClusteredDocument(
                document_id=doc_id,
                filename=doc_map[doc_id].filename,
                title=doc_map[doc_id].title,
                category=doc_map[doc_id].category,
            )
            for doc_id in valid_ids
        ]
        return ClusteringResult(clusters=[], noise_documents=noise, total_documents=len(valid_ids))

    matrix = np.stack([centroids[doc_id] for doc_id in valid_ids], axis=0)
    labels = _cluster_labels(matrix, min_cluster_size)

    # Fetch representative text per document for TF-IDF topic labeling
    doc_texts: dict[str, str] = {}
    for doc_id in valid_ids:
        chunks = (
            db.query(ChunkRecord.text)
            .filter(ChunkRecord.document_id == doc_id)
            .order_by(ChunkRecord.chunk_index)
            .limit(5)
            .all()
        )
        doc_texts[doc_id] = " ".join(c[0] for c in chunks)

    grouped: dict[int, list[str]] = defaultdict(list)
    for doc_id, label in zip(valid_ids, labels, strict=True):
        grouped[int(label)].append(doc_id)

    clusters: list[ClusterInfo] = []
    noise_docs: list[ClusteredDocument] = []

    for label_id, member_ids in sorted(grouped.items()):
        members = [
            ClusteredDocument(
                document_id=did,
                filename=doc_map[did].filename,
                title=doc_map[did].title,
                category=doc_map[did].category,
            )
            for did in member_ids
        ]
        if label_id == -1:
            noise_docs.extend(members)
            continue
        keywords = _extract_cluster_keywords([doc_texts[did] for did in member_ids])
        label_str = ", ".join(keywords[:3]) if keywords else f"Cluster {label_id}"
        clusters.append(
            ClusterInfo(
                cluster_id=label_id,
                label=label_str,
                keywords=keywords,
                documents=members,
            )
        )

    return ClusteringResult(
        clusters=clusters,
        noise_documents=noise_docs,
        total_documents=len(valid_ids),
    )
