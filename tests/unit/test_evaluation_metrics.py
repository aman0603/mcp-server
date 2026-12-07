"""Unit tests for the extended evaluation framework: duplicates, citations, abstention."""

from __future__ import annotations

from backend.evaluation.metrics.citation import (
    aggregate_case_scores,
    collect_cited_document_ids,
    compute_abstention_metrics,
    compute_citation_metrics,
    content_tokens,
)
from backend.evaluation.metrics.duplicates import (
    compute_duplicate_metrics,
    predicted_relation_for,
    unique_pairs,
)
from backend.nlp.rag import Citation, RAGResponse


def _response(answer: str, excerpts: list[str], model_used: str = "extractive-grounded"):
    return RAGResponse(
        query="What encryption protects customer data?",
        answer=answer,
        citations=[
            Citation(
                citation_id=idx,
                document_id=f"doc-{idx}",
                filename=f"file{idx}.txt",
                title=None,
                chunk_index=0,
                excerpt=excerpt,
                score=1.0,
            )
            for idx, excerpt in enumerate(excerpts, start=1)
        ],
        model_used=model_used,
    )


def test_duplicate_metrics_perfect_prediction():
    pairs = [("a", "b", "exact"), ("c", "d", "near")]

    metrics = compute_duplicate_metrics(pairs, pairs)

    assert metrics["pair_precision"] == 1.0
    assert metrics["pair_recall"] == 1.0
    assert metrics["pair_f1"] == 1.0
    assert metrics["relation_accuracy"] == 1.0
    assert metrics["exact_match_recall"] == 1.0


def test_duplicate_metrics_counts_false_positives_and_negatives():
    metrics = compute_duplicate_metrics(
        [("a", "b", "exact"), ("x", "y", "near")], [("a", "b", "exact"), ("c", "d", "near")]
    )

    assert metrics["true_positives"] == 1.0
    assert metrics["false_positives"] == 1.0
    assert metrics["false_negatives"] == 1.0
    assert metrics["pair_precision"] == 0.5
    assert metrics["pair_recall"] == 0.5


def test_duplicate_metrics_are_order_insensitive():
    metrics = compute_duplicate_metrics([("b", "a", "exact")], [("a", "b", "exact")])

    assert metrics["pair_f1"] == 1.0


def test_duplicate_metrics_empty_input():
    metrics = compute_duplicate_metrics([], [])

    assert metrics["pair_f1"] == 0.0
    assert metrics["num_pairs_evaluated"] == 0.0


def test_predicted_relation_mapping():
    assert predicted_relation_for(1.0, True, 0.92) == "exact"
    assert predicted_relation_for(0.95, False, 0.92) == "near"
    assert predicted_relation_for(0.5, False, 0.92) == "none"


def test_unique_pairs_deduplicates():
    assert unique_pairs([("b", "a"), ("a", "b"), ("c", "d")]) == [("a", "b"), ("c", "d")]


def test_content_tokens_removes_stopwords():
    assert "the" not in content_tokens("The policy for the company")
    assert "policy" in content_tokens("The policy for the company")


def test_citation_metrics_detect_supporting_citation():
    response = _response(
        "Data is encrypted with AES-256 [1].",
        ["Customer data is encrypted with AES-256 at rest."],
    )

    metrics = compute_citation_metrics(response, claim="Data is encrypted with AES-256")

    assert metrics["claim_supported"] == 1.0
    assert metrics["citation_precision"] == 1.0
    assert metrics["citation_recall"] == 1.0
    assert metrics["unsupported_claim"] == 0.0


def test_citation_metrics_detect_unsupported_citation():
    response = _response(
        "Revenue tripled this quarter [1].",
        ["Customer data is encrypted with AES-256 at rest."],
    )

    metrics = compute_citation_metrics(response, claim="Revenue tripled this quarter")

    assert metrics["claim_supported"] == 0.0
    assert metrics["unsupported_claim"] == 1.0
    assert metrics["citation_precision"] == 0.0


def test_citation_metrics_count_dangling_markers():
    response = _response("Claim [7].", ["Customer data is encrypted with AES-256 at rest."])

    metrics = compute_citation_metrics(response, claim="Claim")

    assert metrics["dangling_markers"] == 1.0
    assert metrics["num_citations_used"] == 0.0


def test_collect_cited_document_ids():
    response = _response("First [1] second [2].", ["a", "b"])

    assert collect_cited_document_ids(response) == ["doc-1", "doc-2"]


def test_abstention_metrics_for_unanswerable_question():
    response = _response(
        "I could not find supporting information in the knowledge base for this question.",
        [],
        model_used="abstained",
    )

    metrics = compute_abstention_metrics(response, answerable=False)

    assert metrics["abstained"] == 1.0
    assert metrics["correct_behaviour"] == 1.0
    assert metrics["false_answer"] == 0.0


def test_abstention_metrics_penalise_answering_unanswerable_question():
    response = _response(
        "The launch code is ALPHA-7781 [1].", ["The launch code is ALPHA-7781."]
    )

    metrics = compute_abstention_metrics(response, answerable=False)

    assert metrics["correct_behaviour"] == 0.0
    assert metrics["false_answer"] == 1.0
    assert metrics["unsupported_claim_rate"] == 1.0


def test_abstention_metrics_penalise_abstaining_on_answerable_question():
    response = _response("No information found.", [], model_used="abstained")

    metrics = compute_abstention_metrics(response, answerable=True, expected_doc_ids=["doc-1"])

    assert metrics["false_abstention"] == 1.0
    assert metrics["correct_behaviour"] == 0.0


def test_aggregate_case_scores_averages():
    aggregated = aggregate_case_scores([{"a": 1.0, "b": 0.0}, {"a": 0.0, "b": 1.0}])

    assert aggregated == {"a": 0.5, "b": 0.5}


def test_aggregate_case_scores_empty():
    assert aggregate_case_scores([]) == {}
