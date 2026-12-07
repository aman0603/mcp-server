"""Grounded RAG question answering with verifiable source citations."""

from __future__ import annotations

import re
from dataclasses import dataclass

import httpx
from sqlalchemy.orm import Session

from backend.config import Settings, get_settings
from backend.retrieval.hybrid import HybridRetriever, SearchFilters, SearchHit


@dataclass
class Citation:
    """Source citation backing a RAG answer."""

    citation_id: int
    document_id: str
    filename: str
    title: str | None
    chunk_index: int
    excerpt: str
    score: float


@dataclass
class RAGResponse:
    """Grounded answer with supporting citations."""

    query: str
    answer: str
    citations: list[Citation]
    model_used: str


_SENTENCE_RE = re.compile(r"(?<=[.!?])\s+")
_QUERY_TERM_RE = re.compile(r"[a-z0-9]{3,}")

ABSTENTION_ANSWER = (
    "I could not find supporting information in the knowledge base for this question."
)


def _extractive_grounded_answer(query: str, hits: list[SearchHit]) -> str:
    """Synthesize a concise, citation-tagged answer directly from retrieved chunks."""
    if not hits:
        return "No relevant documents were found in the knowledge base to answer this question."

    query_terms = {w.lower() for w in re.findall(r"[a-z0-9]{3,}", query)}
    scored_sentences: list[tuple[int, str, int]] = []

    for idx, hit in enumerate(hits, start=1):
        sentences = [s.strip() for s in _SENTENCE_RE.split(hit.text) if len(s.strip()) > 20]
        if not sentences:
            sentences = [hit.text.strip()]
        for sent in sentences:
            sent_terms = {w.lower() for w in re.findall(r"[a-z0-9]{3,}", sent)}
            overlap = len(query_terms & sent_terms)
            scored_sentences.append((overlap, sent, idx))

    scored_sentences.sort(key=lambda item: item[0], reverse=True)
    selected: list[str] = []
    seen: set[str] = set()
    for _, sent, cite_num in scored_sentences:
        norm = sent.lower()
        if norm in seen:
            continue
        seen.add(norm)
        selected.append(f"{sent} [{cite_num}]")
        if len(selected) >= 4:
            break

    if not selected:
        first_hit = hits[0]
        return f"{first_hit.text[:400].strip()} [1]"
    return " ".join(selected)


def query_support_ratio(query: str, text: str) -> float:
    """Fraction of query content words that appear in a candidate passage."""
    query_terms = {w.lower() for w in _QUERY_TERM_RE.findall(query)}
    if not query_terms:
        return 0.0
    text_terms = {w.lower() for w in _QUERY_TERM_RE.findall(text)}
    return len(query_terms & text_terms) / len(query_terms)


class KnowledgeRAG:
    """Retrieval-Augmented Generation engine with source citations."""

    def __init__(
        self,
        retriever: HybridRetriever,
        settings: Settings | None = None,
    ) -> None:
        self.retriever = retriever
        self.settings = settings or get_settings()

    def ask(
        self,
        db: Session,
        query: str,
        top_k: int = 5,
        filters: SearchFilters | None = None,
    ) -> RAGResponse:
        """Retrieve relevant chunks and generate a grounded answer with citations."""
        hits = self.retriever.search(db=db, query=query, top_k=top_k, filters=filters)

        if self._should_abstain(query, hits):
            return RAGResponse(
                query=query,
                answer=ABSTENTION_ANSWER,
                citations=[],
                model_used="abstained",
            )

        citations = [
            Citation(
                citation_id=idx,
                document_id=hit.document_id,
                filename=hit.filename,
                title=hit.title,
                chunk_index=hit.chunk_index,
                excerpt=hit.text[:280].strip(),
                score=hit.score,
            )
            for idx, hit in enumerate(hits, start=1)
        ]

        endpoint = self.settings.llm_endpoint()
        if hits and endpoint:
            answer = self._call_llm(query, hits, *endpoint)
            model_used = endpoint[2]
        else:
            answer = _extractive_grounded_answer(query, hits)
            model_used = "extractive-grounded"

        return RAGResponse(
            query=query,
            answer=answer,
            citations=citations,
            model_used=model_used,
        )

    def _should_abstain(self, query: str, hits: list[SearchHit]) -> bool:
        """Decide whether the retrieved evidence is too weak to answer.

        The rule is a content-word coverage check between the question and the
        best retrieved passage. It is disabled (``threshold <= 0``) by default.
        """
        threshold = float(getattr(self.settings, "rag_abstention_min_overlap", 0.0) or 0.0)
        if threshold <= 0:
            return False
        if not hits:
            return True
        best_ratio = max(query_support_ratio(query, hit.text) for hit in hits)
        return best_ratio < threshold

    def _call_llm(self, query: str, hits: list[SearchHit], base_url: str, api_key: str, model: str) -> str:
        """Call an OpenAI-style /chat/completions endpoint (OpenAI, Gemini compat layer, OpenRouter)."""
        context_blocks = [
            f"[{idx}] Source: {h.filename} (chunk {h.chunk_index})\n{h.text}"
            for idx, h in enumerate(hits, start=1)
        ]
        prompt = (
            "Answer the user's question using ONLY the provided enterprise document excerpts. "
            "Cite sources inline using [1], [2], etc. If the context does not contain the answer, say so.\n\n"
            f"Context:\n{chr(10).join(context_blocks)}\n\n"
            f"Question: {query}"
        )
        url = f"{base_url}/chat/completions"
        headers = {
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
        }
        payload = {
            "model": model,
            "messages": [
                {"role": "system", "content": "You are an enterprise knowledge assistant."},
                {"role": "user", "content": prompt},
            ],
            "temperature": 0.1,
        }
        with httpx.Client(timeout=30.0) as client:
            resp = client.post(url, headers=headers, json=payload)
            resp.raise_for_status()
            data = resp.json()
        # OpenRouter can answer HTTP 200 with an error body; Gemini can return empty content when blocked.
        content = (data.get("choices") or [{}])[0].get("message", {}).get("content")
        if "error" in data or not content:
            raise RuntimeError(f"LLM call to {url} returned no answer: {data.get('error') or 'empty content'}")
        return content.strip()
