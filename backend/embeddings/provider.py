"""Embedding generation using Sentence Transformers or deterministic hashing."""

from __future__ import annotations

import hashlib
import re
from abc import ABC, abstractmethod
from collections.abc import Sequence
from functools import lru_cache

import numpy as np

from backend.config import Settings, get_settings

_TOKEN_RE = re.compile(r"[a-z0-9]+")


def _l2_normalize(vectors: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(vectors, axis=1, keepdims=True)
    norms = np.where(norms == 0, 1.0, norms)
    return (vectors / norms).astype(np.float32)


class EmbeddingProvider(ABC):
    """Abstract interface for text embedding models."""

    dimension: int

    @abstractmethod
    def embed_texts(self, texts: Sequence[str]) -> np.ndarray:
        """Return an L2-normalized (N, D) float32 array for input texts."""

    def embed_query(self, text: str) -> np.ndarray:
        """Return an L2-normalized 1D float32 vector for a single query."""
        return self.embed_texts([text])[0]


class SentenceTransformerProvider(EmbeddingProvider):
    """Dense semantic embeddings powered by sentence-transformers."""

    def __init__(self, model_name: str = "all-MiniLM-L6-v2", dimension: int = 384) -> None:
        self.model_name = model_name
        self.dimension = dimension
        self._model = None

    def _load(self):
        if self._model is None:
            from sentence_transformers import SentenceTransformer

            self._model = SentenceTransformer(self.model_name)
            dim = self._model.get_sentence_embedding_dimension()
            if dim:
                self.dimension = int(dim)
        return self._model

    def embed_texts(self, texts: Sequence[str]) -> np.ndarray:
        if not texts:
            return np.zeros((0, self.dimension), dtype=np.float32)
        model = self._load()
        vecs = model.encode(
            list(texts),
            convert_to_numpy=True,
            normalize_embeddings=True,
            show_progress_bar=False,
        )
        return np.asarray(vecs, dtype=np.float32)


class HashingEmbeddingProvider(EmbeddingProvider):
    """Lightweight, deterministic token+bigram hashing embeddings (offline-safe)."""

    def __init__(self, dimension: int = 384) -> None:
        self.dimension = dimension

    def embed_texts(self, texts: Sequence[str]) -> np.ndarray:
        if not texts:
            return np.zeros((0, self.dimension), dtype=np.float32)
        matrix = np.zeros((len(texts), self.dimension), dtype=np.float32)
        for row_idx, text in enumerate(texts):
            tokens = _TOKEN_RE.findall(text.lower())
            features = list(tokens) + [
                f"{tokens[i]}_{tokens[i + 1]}" for i in range(len(tokens) - 1)
            ]
            for feat in features:
                digest = hashlib.blake2b(feat.encode("utf-8"), digest_size=8).digest()
                bucket = int.from_bytes(digest[:4], "little") % self.dimension
                sign = 1.0 if (digest[4] & 1) == 0 else -1.0
                matrix[row_idx, bucket] += sign
        return _l2_normalize(matrix)


@lru_cache(maxsize=4)
def _cached_provider(provider_name: str, model_name: str, dimension: int) -> EmbeddingProvider:
    if provider_name == "hashing":
        return HashingEmbeddingProvider(dimension=dimension)
    return SentenceTransformerProvider(model_name=model_name, dimension=dimension)


def get_embedding_provider(settings: Settings | None = None) -> EmbeddingProvider:
    """Return the configured embedding provider."""
    cfg = settings or get_settings()
    return _cached_provider(cfg.embedding_provider, cfg.embedding_model, cfg.embedding_dimension)
