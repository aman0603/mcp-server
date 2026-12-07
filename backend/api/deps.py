"""Dependency injection helpers for FastAPI and service wiring."""

from __future__ import annotations

from functools import lru_cache

from backend.classification.classifier import DocumentClassifier
from backend.config import Settings, get_settings
from backend.embeddings.provider import EmbeddingProvider, get_embedding_provider
from backend.ingestion.pipeline import IngestionPipeline
from backend.nlp.rag import KnowledgeRAG
from backend.retrieval.hybrid import HybridRetriever
from backend.retrieval.qdrant_store import QdrantVectorStore


@lru_cache(maxsize=1)
def get_vector_store() -> QdrantVectorStore:
    """Return singleton QdrantVectorStore configured from settings."""
    return QdrantVectorStore.from_settings(get_settings())


def get_embedder() -> EmbeddingProvider:
    """Return configured EmbeddingProvider."""
    return get_embedding_provider(get_settings())


def get_ingestion_pipeline() -> IngestionPipeline:
    """Return IngestionPipeline wired to vector store and embedder."""
    settings: Settings = get_settings()
    return IngestionPipeline(
        vector_store=get_vector_store(),
        embedder=get_embedder(),
        settings=settings,
    )


def get_retriever() -> HybridRetriever:
    """Return HybridRetriever configured with RRF weights."""
    settings = get_settings()
    return HybridRetriever(
        vector_store=get_vector_store(),
        embedder=get_embedder(),
        vector_weight=settings.hybrid_vector_weight,
        bm25_weight=settings.hybrid_bm25_weight,
    )


def get_rag_engine() -> KnowledgeRAG:
    """Return KnowledgeRAG engine."""
    return KnowledgeRAG(retriever=get_retriever(), settings=get_settings())


@lru_cache(maxsize=1)
def get_classifier() -> DocumentClassifier:
    """Return DocumentClassifier."""
    return DocumentClassifier(embedder=get_embedder())
