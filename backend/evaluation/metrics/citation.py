"""Citation correctness, unsupported-claim and abstention metrics."""

from __future__ import annotations

import re
from collections.abc import Sequence

from backend.nlp.rag import RAGResponse

_TOKEN_RE = re.compile(r"[a-z0-9]{3,}")
_CITE_MARKER_RE = re.compile(r"\[(\d+)\]")

_STOPWORDS = {
    "the", "and", "for", "with", "that", "this", "from", "are", "was", "were",
    "have", "has", "had", "not", "but", "can", "will", "must", "all", "any",
    "into", "about", "their", "they", "which", "when", "where", "what", "how",
    "using", "used", "use",
}


def content_tokens(text: str) -> set[str]:
    """Return lower-cased content words with stopwords removed."""
    return {t for t in _TOKEN_RE.findall(text.lower()) if t not in _STOPWORDS}


def _support_ratio(claim_tokens: set[str], text: str) -> float:
    """Fraction of claim tokens present in a candidate supporting text."""
    if not claim_tokens:
        return 0.0
    text_tokens = content_tokens(text)
    return len(claim_tokens & text_tokens) / len(claim_tokens)


def compute_citation_metrics(
    response: RAGResponse,
    claim: str,
    expected_doc_ids: Sequence[str] | None = None,
    support_threshold: float = 0.5,
) -> dict[str, float]:
    """Measure whether the citations attached to an answer actually support a claim.

    A citation supports the claim when the cited excerpt covers at least
    ``support_threshold`` of the claim's content words.
    """
    claim_tokens = content_tokens(claim)
    cited_markers = [int(m) for m in _CITE_MARKER_RE.findall(response.answer)]
    citation_by_id = {c.citation_id: c for c in response.citations}

    used_citations = [citation_by_id[cid] for cid in cited_markers if cid in citation_by_id]
    dangling_markers = len(cited_markers) - len(used_citations)

    supporting_citations = [
        citation
        for citation in used_citations
        if _support_ratio(claim_tokens, citation.excerpt) >= support_threshold
    ]
    supporting_doc_ids = {c.document_id for c in supporting_citations}

    citation_precision = (
        len(supporting_citations) / len(used_citations) if used_citations else 0.0
    )

    expected = set(expected_doc_ids or [])
    if expected:
        expected_recall = len(supporting_doc_ids & expected) / len(expected)
    else:
        expected_recall = 1.0 if supporting_doc_ids else 0.0

    claim_supported = bool(supporting_doc_ids)
    unsupported = not claim_supported

    return {
        "citation_precision": round(citation_precision, 4),
        "citation_recall": round(expected_recall, 4),
        "claim_supported": 1.0 if claim_supported else 0.0,
        "unsupported_claim": 1.0 if unsupported else 0.0,
        "dangling_markers": float(dangling_markers),
        "num_citations_used": float(len(used_citations)),
    }


def compute_abstention_metrics(
    response: RAGResponse,
    answerable: bool,
    expected_doc_ids: Sequence[str] | None = None,
    support_threshold: float = 0.5,
) -> dict[str, float]:
    """Score whether the system abstained when it should have and answered when it could.

    An answer is treated as an abstention when the engine reports no supporting
    citations or explicitly flags the response as abstained.
    """
    abstained = response.model_used == "abstained" or not response.citations

    if answerable:
        expected_doc = set(expected_doc_ids or [])
        retrieved_docs = {c.document_id for c in response.citations}
        answerable_hit = 1.0 if (not expected_doc or retrieved_docs & expected_doc) else 0.0
        return {
            "abstained": 1.0 if abstained else 0.0,
            "correct_behaviour": 0.0 if abstained else answerable_hit,
            "false_abstention": 1.0 if abstained else 0.0,
            "false_answer": 0.0,
            "unsupported_claim_rate": 0.0 if not abstained else 1.0,
        }

    return {
        "abstained": 1.0 if abstained else 0.0,
        "correct_behaviour": 1.0 if abstained else 0.0,
        "false_abstention": 0.0,
        "false_answer": 0.0 if abstained else 1.0,
        "unsupported_claim_rate": 0.0 if abstained else 1.0,
    }


def aggregate_case_scores(case_scores: Sequence[dict[str, float]]) -> dict[str, float]:
    """Average a list of per-case metric dictionaries."""
    if not case_scores:
        return {}
    keys = sorted({key for score in case_scores for key in score})
    return {
        key: round(sum(float(score.get(key, 0.0)) for score in case_scores) / len(case_scores), 4)
        for key in keys
    }


def collect_cited_document_ids(response: RAGResponse) -> list[str]:
    """Return the document ids referenced by inline citation markers."""
    citation_by_id = {c.citation_id: c for c in response.citations}
    ids: list[str] = []
    for marker in _CITE_MARKER_RE.findall(response.answer):
        citation = citation_by_id.get(int(marker))
        if citation:
            ids.append(citation.document_id)
    return ids
