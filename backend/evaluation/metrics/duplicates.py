"""Duplicate detection metrics: pairwise precision/recall/F1 and relation accuracy."""

from __future__ import annotations

from collections.abc import Iterable, Sequence

Pair = tuple[str, str]


def _canonical_pair(doc_a: str, doc_b: str) -> Pair:
    return (doc_a, doc_b) if doc_a <= doc_b else (doc_b, doc_a)


def _relation_of(pair: Pair, relation_lookup: dict[Pair, str]) -> str:
    return relation_lookup.get(pair, "none")


def compute_duplicate_metrics(
    predicted_pairs: Sequence[tuple[str, str, str]],
    expected_pairs: Sequence[tuple[str, str, str]],
) -> dict[str, float]:
    """Evaluate predicted duplicate pairs against labelled ground truth.

    ``predicted_pairs`` and ``expected_pairs`` contain ``(doc_a, doc_b, relation)``
    triples where relation is one of ``exact``, ``near`` or ``none``.
    """
    predicted_map = {
        _canonical_pair(a, b): relation for a, b, relation in predicted_pairs
    }
    expected_map = {
        _canonical_pair(a, b): relation for a, b, relation in expected_pairs
    }

    predicted_positive: set[Pair] = {
        pair for pair, relation in predicted_map.items() if relation != "none"
    }
    expected_positive: set[Pair] = {
        pair for pair, relation in expected_map.items() if relation != "none"
    }

    true_positive = len(predicted_positive & expected_positive)
    false_positive = len(predicted_positive - expected_positive)
    false_negative = len(expected_positive - predicted_positive)

    precision = (
        true_positive / (true_positive + false_positive)
        if (true_positive + false_positive)
        else 0.0
    )
    recall = (
        true_positive / (true_positive + false_negative)
        if (true_positive + false_negative)
        else 0.0
    )
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) else 0.0

    relation_correct = 0
    relation_total = 0
    for pair, expected_relation in expected_map.items():
        relation_total += 1
        predicted_relation = predicted_map.get(pair, "none")
        if predicted_relation == expected_relation:
            relation_correct += 1

    exact_correct = sum(
        1
        for pair, relation in expected_map.items()
        if relation == "exact" and predicted_map.get(pair) == "exact"
    )
    exact_total = sum(1 for relation in expected_map.values() if relation == "exact")

    return {
        "pair_precision": round(precision, 4),
        "pair_recall": round(recall, 4),
        "pair_f1": round(f1, 4),
        "relation_accuracy": round(
            relation_correct / relation_total if relation_total else 0.0, 4
        ),
        "exact_match_recall": round(
            exact_correct / exact_total if exact_total else 0.0, 4
        ),
        "true_positives": float(true_positive),
        "false_positives": float(false_positive),
        "false_negatives": float(false_negative),
        "num_pairs_evaluated": float(relation_total),
    }


def predicted_relation_for(
    similarity: float,
    exact: bool,
    threshold: float = 0.92,
) -> str:
    """Map a detected pair onto the ``exact``/``near``/``none`` relation scale."""
    if exact:
        return "exact"
    if similarity >= threshold:
        return "near"
    return "none"


def unique_pairs(pairs: Iterable[Pair]) -> list[Pair]:
    """Return de-duplicated canonical pairs preserving input order."""
    seen: set[Pair] = set()
    result: list[Pair] = []
    for doc_a, doc_b in pairs:
        pair = _canonical_pair(doc_a, doc_b)
        if pair not in seen:
            seen.add(pair)
            result.append(pair)
    return result
