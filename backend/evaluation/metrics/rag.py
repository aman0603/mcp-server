"""RAG quality metrics: faithfulness, answer relevancy, context precision/recall, citation accuracy, hallucination rate."""

from __future__ import annotations

import re
from collections.abc import Sequence

from backend.nlp.rag import RAGResponse

_TOKEN_RE = re.compile(r"[a-z0-9]{3,}")
_CITE_MARKER_RE = re.compile(r"\[(\d+)\]")
_SENTENCE_RE = re.compile(r"(?<=[.!?])\s+")

_STOPWORDS = {
    "the", "and", "for", "with", "that", "this", "from", "are", "was", "were",
    "have", "has", "had", "not", "but", "can", "will", "must", "all", "any",
    "into", "about", "their", "they", "which", "when", "where", "what", "how",
}


def _content_tokens(text: str) -> set[str]:
    return {t for t in _TOKEN_RE.findall(text.lower()) if t not in _STOPWORDS}


def compute_rag_metrics(
    response: RAGResponse,
    expected_answer: str,
    expected_doc_ids: Sequence[str] | None = None,
) -> dict[str, float]:
    """Compute groundedness, relevancy, context, and citation metrics for a RAG response."""
    answer_clean = _CITE_MARKER_RE.sub("", response.answer).strip()
    answer_tokens = _content_tokens(answer_clean)
    query_tokens = _content_tokens(response.query)
    expected_tokens = _content_tokens(expected_answer)
    context_text = " ".join(c.excerpt for c in response.citations)
    context_tokens = _content_tokens(context_text)

    # 1. Faithfulness: fraction of answer sentences supported by retrieved context tokens
    sentences = [s.strip() for s in _SENTENCE_RE.split(answer_clean) if len(s.strip()) > 10]
    if not sentences and answer_clean:
        sentences = [answer_clean]

    supported_sentences = 0
    for sent in sentences:
        s_tokens = _content_tokens(sent)
        if not s_tokens:
            supported_sentences += 1
            continue
        overlap_ratio = len(s_tokens & context_tokens) / len(s_tokens)
        if overlap_ratio >= 0.35:
            supported_sentences += 1

    faithfulness = (supported_sentences / len(sentences)) if sentences else 0.0
    hallucination_rate = max(0.0, 1.0 - faithfulness)

    # 2. Answer relevancy: overlap of answer with query & expected answer concepts
    target_tokens = query_tokens | expected_tokens
    if target_tokens and answer_tokens:
        answer_relevancy = min(1.0, len(answer_tokens & target_tokens) / max(1, len(expected_tokens or target_tokens)))
    else:
        answer_relevancy = 0.0

    # 3. Context precision & recall
    retrieved_doc_ids = [c.document_id for c in response.citations]
    if expected_doc_ids:
        exp_set = set(expected_doc_ids)
        rel_retrieved = [d for d in retrieved_doc_ids if d in exp_set]
        context_precision = len(rel_retrieved) / max(1, len(retrieved_doc_ids))
        context_recall = len(set(rel_retrieved)) / len(exp_set)
    else:
        # Token-based fallback when expected_doc_ids are not provided
        context_precision = (
            sum(1 for c in response.citations if len(_content_tokens(c.excerpt) & expected_tokens) > 0)
            / max(1, len(response.citations))
        )
        context_recall = len(context_tokens & expected_tokens) / max(1, len(expected_tokens))

    # 4. Citation accuracy: inline [N] markers map to valid citations
    valid_ids = {c.citation_id for c in response.citations}
    used_ids = [int(m) for m in _CITE_MARKER_RE.findall(response.answer)]
    if not response.citations:
        citation_accuracy = 1.0 if not used_ids else 0.0
    elif not used_ids:
        citation_accuracy = 0.0
    else:
        valid_used = sum(1 for cid in used_ids if cid in valid_ids)
        citation_accuracy = valid_used / len(used_ids)

    return {
        "faithfulness": round(faithfulness, 4),
        "answer_relevancy": round(answer_relevancy, 4),
        "context_precision": round(context_precision, 4),
        "context_recall": round(context_recall, 4),
        "citation_accuracy": round(citation_accuracy, 4),
        "hallucination_rate": round(hallucination_rate, 4),
    }
