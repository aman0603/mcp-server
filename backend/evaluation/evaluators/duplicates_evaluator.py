"""Duplicate detection evaluator over a labelled pair dataset."""

from __future__ import annotations

from dataclasses import dataclass, field

from sqlalchemy.orm import Session

from backend.evaluation.metrics.duplicates import (
    compute_duplicate_metrics,
    predicted_relation_for,
)
from backend.nlp.duplicates import detect_duplicates
from backend.retrieval.qdrant_store import QdrantVectorStore


@dataclass
class DuplicateCase:
    """Labelled pair of documents and their expected duplicate relation."""

    doc_a_id: str
    doc_b_id: str
    expected_relation: str


@dataclass
class DuplicateEvaluationReport:
    """Aggregated duplicate detection quality."""

    num_cases: int
    pair_precision: float
    pair_recall: float
    pair_f1: float
    relation_accuracy: float
    exact_match_recall: float
    true_positives: float
    false_positives: float
    false_negatives: float
    threshold: float
    failed_pairs: list[dict[str, str]] = field(default_factory=list)


def evaluate_duplicate_detection(
    db: Session,
    vector_store: QdrantVectorStore,
    cases: list[DuplicateCase],
    logical_to_uuid: dict[str, str],
    similarity_threshold: float = 0.92,
) -> DuplicateEvaluationReport:
    """Compare detected duplicate pairs with the labelled ground truth."""
    group = detect_duplicates(
        db=db, vector_store=vector_store, similarity_threshold=similarity_threshold
    )

    predicted: list[tuple[str, str, str]] = []
    for pair in group.exact_duplicates:
        predicted.append(
            (
                logical_to_uuid_inverse(logical_to_uuid, pair.doc_a_id),
                logical_to_uuid_inverse(logical_to_uuid, pair.doc_b_id),
                "exact",
            )
        )
    for pair in group.near_duplicates:
        predicted.append(
            (
                logical_to_uuid_inverse(logical_to_uuid, pair.doc_a_id),
                logical_to_uuid_inverse(logical_to_uuid, pair.doc_b_id),
                "near",
            )
        )

    expected: list[tuple[str, str, str]] = [
        (case.doc_a_id, case.doc_b_id, case.expected_relation) for case in cases
    ]

    metrics = compute_duplicate_metrics(predicted, expected)

    predicted_map = {
        (a, b) if a <= b else (b, a): relation for a, b, relation in predicted
    }
    failed: list[dict[str, str]] = []
    for case in cases:
        key = (
            (case.doc_a_id, case.doc_b_id)
            if case.doc_a_id <= case.doc_b_id
            else (case.doc_b_id, case.doc_a_id)
        )
        found = predicted_map.get(key, "none")
        if found != case.expected_relation:
            failed.append(
                {
                    "pair": f"{case.doc_a_id}|{case.doc_b_id}",
                    "expected": case.expected_relation,
                    "predicted": found,
                }
            )

    return DuplicateEvaluationReport(
        num_cases=len(cases),
        pair_precision=metrics["pair_precision"],
        pair_recall=metrics["pair_recall"],
        pair_f1=metrics["pair_f1"],
        relation_accuracy=metrics["relation_accuracy"],
        exact_match_recall=metrics["exact_match_recall"],
        true_positives=metrics["true_positives"],
        false_positives=metrics["false_positives"],
        false_negatives=metrics["false_negatives"],
        threshold=similarity_threshold,
        failed_pairs=failed,
    )


def logical_to_uuid_inverse(logical_to_uuid: dict[str, str], uuid_value: str) -> str:
    """Map a stored document uuid back to its logical dataset id."""
    for logical, stored in logical_to_uuid.items():
        if stored == uuid_value:
            return logical
    return uuid_value


def relation_for_similarity(
    similarity: float, exact: bool, threshold: float = 0.92
) -> str:
    """Public wrapper around the duplicate relation mapping."""
    return predicted_relation_for(similarity, exact, threshold)
