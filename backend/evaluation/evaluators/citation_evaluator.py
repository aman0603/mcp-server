"""Citation correctness, unsupported-claim and abstention evaluators."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from sqlalchemy.orm import Session

from backend.evaluation.metrics.citation import (
    aggregate_case_scores,
    compute_abstention_metrics,
    compute_citation_metrics,
)
from backend.nlp.rag import KnowledgeRAG


@dataclass
class CitationCase:
    """A claim with the documents that are expected to support it."""

    claim_id: str
    query: str
    claim: str
    expected_doc_ids: list[str]
    supported: bool


@dataclass
class CitationEvaluationReport:
    """Aggregated citation correctness report."""

    num_cases: int
    citation_precision: float
    citation_recall: float
    claim_support_rate: float
    unsupported_claim_rate: float
    dangling_markers: float
    failed_cases: list[dict[str, str]] = field(default_factory=list)


@dataclass
class AbstentionCase:
    """A question labelled as answerable or not."""

    query: str
    answerable: bool
    expected_doc_ids: list[str] = field(default_factory=list)


@dataclass
class AbstentionEvaluationReport:
    """Aggregated abstention behaviour report."""

    num_cases: int
    num_answerable: int
    num_unanswerable: int
    abstention_accuracy: float
    false_abstention_rate: float
    false_answer_rate: float
    unsupported_claim_rate: float
    failed_cases: list[dict[str, str]] = field(default_factory=list)


def evaluate_citations(
    db: Session,
    rag_engine: KnowledgeRAG,
    cases: list[CitationCase],
    top_k: int = 5,
) -> CitationEvaluationReport:
    """Measure whether answers cite documents that actually support the claim."""
    if not cases:
        return CitationEvaluationReport(
            num_cases=0,
            citation_precision=0.0,
            citation_recall=0.0,
            claim_support_rate=0.0,
            unsupported_claim_rate=0.0,
            dangling_markers=0.0,
        )

    case_scores: list[dict[str, float]] = []
    failed: list[dict[str, str]] = []

    for case in cases:
        response = rag_engine.ask(db=db, query=case.query, top_k=top_k)
        scores = compute_citation_metrics(
            response=response,
            claim=case.claim,
            expected_doc_ids=case.expected_doc_ids,
        )
        case_scores.append(scores)
        if scores["claim_supported"] == 0.0:
            failed.append(
                {
                    "claim_id": case.claim_id,
                    "query": case.query,
                    "reason": "no citation supports the claim",
                }
            )

    aggregated = aggregate_case_scores(case_scores)
    return CitationEvaluationReport(
        num_cases=len(cases),
        citation_precision=aggregated.get("citation_precision", 0.0),
        citation_recall=aggregated.get("citation_recall", 0.0),
        claim_support_rate=aggregated.get("claim_supported", 0.0),
        unsupported_claim_rate=aggregated.get("unsupported_claim", 0.0),
        dangling_markers=aggregated.get("dangling_markers", 0.0),
        failed_cases=failed,
    )


def evaluate_abstention(
    db: Session,
    rag_engine: KnowledgeRAG,
    cases: list[AbstentionCase],
    top_k: int = 5,
) -> AbstentionEvaluationReport:
    """Measure whether the engine abstains on unanswerable questions."""
    if not cases:
        return AbstentionEvaluationReport(
            num_cases=0,
            num_answerable=0,
            num_unanswerable=0,
            abstention_accuracy=0.0,
            false_abstention_rate=0.0,
            false_answer_rate=0.0,
            unsupported_claim_rate=0.0,
        )

    case_scores: list[dict[str, float]] = []
    failed: list[dict[str, str]] = []

    for case in cases:
        response = rag_engine.ask(db=db, query=case.query, top_k=top_k)
        scores = compute_abstention_metrics(
            response=response,
            answerable=case.answerable,
            expected_doc_ids=case.expected_doc_ids,
        )
        case_scores.append(scores)
        if scores["correct_behaviour"] == 0.0:
            failed.append(
                {
                    "query": case.query,
                    "expected": "answer" if case.answerable else "abstain",
                    "actual": "abstain" if scores["abstained"] == 1.0 else "answer",
                }
            )

    aggregated = aggregate_case_scores(case_scores)
    num_answerable = sum(1 for case in cases if case.answerable)
    return AbstentionEvaluationReport(
        num_cases=len(cases),
        num_answerable=num_answerable,
        num_unanswerable=len(cases) - num_answerable,
        abstention_accuracy=aggregated.get("correct_behaviour", 0.0),
        false_abstention_rate=aggregated.get("false_abstention", 0.0),
        false_answer_rate=aggregated.get("false_answer", 0.0),
        unsupported_claim_rate=aggregated.get("unsupported_claim_rate", 0.0),
        failed_cases=failed,
    )


def citation_case_from_dict(
    row: dict[str, Any], logical_to_uuid: dict[str, str]
) -> CitationCase:
    """Build a citation case from a dataset row."""
    expected = [
        logical_to_uuid.get(doc_id, doc_id)
        for doc_id in (row.get("expected_doc_ids") or [])
    ]
    return CitationCase(
        claim_id=str(row.get("claim_id", "")),
        query=str(row.get("query", "")),
        claim=str(row.get("claim", "")),
        expected_doc_ids=expected,
        supported=bool(row.get("supported", True)),
    )


def abstention_case_from_dict(
    row: dict[str, Any], logical_to_uuid: dict[str, str]
) -> AbstentionCase:
    """Build an abstention case from a dataset row."""
    expected = [
        logical_to_uuid.get(doc_id, doc_id)
        for doc_id in (row.get("expected_doc_ids") or [])
    ]
    return AbstentionCase(
        query=str(row.get("query", "")),
        answerable=bool(row.get("answerable", True)),
        expected_doc_ids=expected,
    )


def optional_mapping(value: dict[str, str] | None) -> dict[str, str]:
    """Return a copy of an optional mapping (helper for dataset adapters)."""
    return dict(value or {})
