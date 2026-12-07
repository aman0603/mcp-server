"""BM25 lexical search over stored document chunks.

The scorer uses the Lucene style IDF (``log(1 + (N - df + 0.5) / (df + 0.5))``)
which stays positive for every term. The classic Robertson IDF becomes
negative when a term appears in more than half of the corpus, which made
lexical retrieval return nothing at all on small corpora.
"""

from __future__ import annotations

import math
import re
from collections import Counter
from dataclasses import dataclass
from typing import Any

from sqlalchemy.orm import Session

from backend.db.models import ChunkRecord, DocumentRecord

_WORD_RE = re.compile(r"[a-z0-9]+")


def _tokenize(text: str) -> list[str]:
    return _WORD_RE.findall(text.lower())


@dataclass
class BM25Hit:
    """Single lexical search match."""

    chunk_id: str
    score: float
    payload: dict[str, Any]


class BM25Retriever:
    """Computes BM25 scores over database chunks matching optional metadata filters."""

    def __init__(self, k1: float = 1.5, b: float = 0.75) -> None:
        self.k1 = k1
        self.b = b

    def _scores(self, query_tokens: list[str], corpus_tokens: list[list[str]]) -> list[float]:
        """Score every document in the corpus against the query."""
        total_docs = len(corpus_tokens)
        if total_docs == 0 or not query_tokens:
            return []

        doc_freq: Counter[str] = Counter()
        for tokens in corpus_tokens:
            doc_freq.update(set(tokens))

        avg_doc_len = sum(len(tokens) for tokens in corpus_tokens) / total_docs
        avg_doc_len = avg_doc_len or 1.0

        query_counts = Counter(query_tokens)
        scores: list[float] = []
        for tokens in corpus_tokens:
            term_freq = Counter(tokens)
            doc_len = len(tokens) or 1
            score = 0.0
            for term, query_term_count in query_counts.items():
                tf = term_freq.get(term, 0)
                if tf == 0:
                    continue
                df = doc_freq.get(term, 0)
                idf = math.log(1.0 + (total_docs - df + 0.5) / (df + 0.5))
                numerator = tf * (self.k1 + 1.0)
                denominator = tf + self.k1 * (
                    1.0 - self.b + self.b * doc_len / avg_doc_len
                )
                score += idf * (numerator / denominator) * query_term_count
            scores.append(score)
        return scores

    def search(
        self,
        db: Session,
        query: str,
        top_k: int = 10,
        filters: dict[str, Any] | None = None,
    ) -> list[BM25Hit]:
        query_tokens = _tokenize(query)
        if not query_tokens:
            return []

        stmt = db.query(ChunkRecord, DocumentRecord).join(
            DocumentRecord, ChunkRecord.document_id == DocumentRecord.id
        )
        if filters:
            if filters.get("author"):
                stmt = stmt.filter(DocumentRecord.author == filters["author"])
            if filters.get("category"):
                stmt = stmt.filter(DocumentRecord.category == filters["category"])
            if filters.get("source"):
                stmt = stmt.filter(DocumentRecord.source == filters["source"])
            if filters.get("document_id"):
                stmt = stmt.filter(DocumentRecord.id == filters["document_id"])
            if filters.get("tenant_id"):
                stmt = stmt.filter(DocumentRecord.tenant_id == filters["tenant_id"])

        rows = stmt.all()
        if not rows:
            return []

        corpus_tokens = [_tokenize(chunk.text) for chunk, _ in rows]
        scores = self._scores(query_tokens, corpus_tokens)

        ranked_indices = sorted(
            range(len(rows)), key=lambda i: float(scores[i]), reverse=True
        )[:top_k]

        hits: list[BM25Hit] = []
        for idx in ranked_indices:
            score = float(scores[idx])
            if score <= 0:
                continue
            chunk, doc = rows[idx]
            hits.append(
                BM25Hit(
                    chunk_id=chunk.id,
                    score=score,
                    payload={
                        "document_id": doc.id,
                        "chunk_index": chunk.chunk_index,
                        "filename": doc.filename,
                        "title": doc.title,
                        "author": doc.author,
                        "category": doc.category,
                        "source": doc.source,
                        "created_at": doc.created_at.isoformat() if doc.created_at else None,
                        "text": chunk.text,
                    },
                )
            )
        return hits
