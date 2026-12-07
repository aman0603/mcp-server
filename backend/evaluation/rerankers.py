"""Pluggable rerankers applied on top of retriever output.

A reranker receives the query and the candidate hits from any retrieval
strategy and returns them reordered. The implementations here are dependency
free so they run offline; a cross-encoder can be plugged in through the same
interface.
"""

from __future__ import annotations

import re
from abc import ABC, abstractmethod
from collections.abc import Sequence

import numpy as np

from backend.embeddings.provider import EmbeddingProvider
from backend.retrieval.hybrid import SearchHit

_TOKEN_RE = re.compile(r"[a-z0-9]{3,}")


def _tokens(text: str) -> set[str]:
    return {t for t in _TOKEN_RE.findall(text.lower())}


class Reranker(ABC):
    """Reorders retrieved hits for a given query."""

    name: str = "base"

    @abstractmethod
    def rerank(self, query: str, hits: Sequence[SearchHit], top_k: int) -> list[SearchHit]:
        """Return the hits reordered by relevance to the query."""

    @staticmethod
    def _slice(hits: Sequence[SearchHit], top_k: int) -> list[SearchHit]:
        return list(hits[:top_k])


class NoReranker(Reranker):
    """Pass-through reranker that preserves the retriever ordering."""

    name = "none"

    def rerank(self, query: str, hits: Sequence[SearchHit], top_k: int) -> list[SearchHit]:
        return self._slice(hits, top_k)


class LexicalOverlapReranker(Reranker):
    """Reranks hits by query-term coverage with an exact phrase bonus."""

    name = "lexical"

    def __init__(self, phrase_bonus: float = 0.5) -> None:
        self.phrase_bonus = phrase_bonus

    def _score(self, query: str, hit: SearchHit) -> float:
        query_terms = _tokens(query)
        if not query_terms:
            return 0.0
        text_terms = _tokens(hit.text)
        overlap = len(query_terms & text_terms) / len(query_terms)
        phrase = 1.0 if query.strip().lower() in hit.text.lower() else 0.0
        return overlap + self.phrase_bonus * phrase

    def rerank(self, query: str, hits: Sequence[SearchHit], top_k: int) -> list[SearchHit]:
        scored = [(self._score(query, hit), idx, hit) for idx, hit in enumerate(hits)]
        scored.sort(key=lambda item: (-item[0], item[1]))
        return [hit for _, _, hit in scored[:top_k]]


class EmbeddingReranker(Reranker):
    """Reranks hits by cosine similarity between the query and chunk text."""

    name = "embedding"

    def __init__(self, embedder: EmbeddingProvider) -> None:
        self.embedder = embedder

    def rerank(self, query: str, hits: Sequence[SearchHit], top_k: int) -> list[SearchHit]:
        if not hits:
            return []
        query_vec = self.embedder.embed_query(query)
        chunk_vecs = self.embedder.embed_texts([hit.text for hit in hits])
        sims = np.dot(chunk_vecs, query_vec)
        scored = [(float(sim), idx, hit) for idx, (sim, hit) in enumerate(zip(sims, hits, strict=True))]
        scored.sort(key=lambda item: (-item[0], item[1]))
        return [hit for _, _, hit in scored[:top_k]]


RERANKERS = {
    "none": NoReranker,
    "lexical": LexicalOverlapReranker,
    "embedding": EmbeddingReranker,
}


def build_reranker(name: str, embedder: EmbeddingProvider | None = None) -> Reranker:
    """Instantiate a reranker by name."""
    key = (name or "none").lower()
    if key == "embedding":
        if embedder is None:
            raise ValueError("embedding reranker requires an embedder")
        return EmbeddingReranker(embedder)
    if key == "lexical":
        return LexicalOverlapReranker()
    return NoReranker()
