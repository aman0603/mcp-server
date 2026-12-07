"""RAG evaluator measuring faithfulness, relevancy, context precision/recall, and citations."""

from __future__ import annotations

from dataclasses import dataclass, field

from sqlalchemy.orm import Session

from backend.evaluation.metrics.rag import compute_rag_metrics
from backend.nlp.rag import KnowledgeRAG


@dataclass
class RAGCase:
    """Ground-truth RAG evaluation question."""

    query: str
    expected_answer: str
    expected_doc_ids: list[str] | None = None


@dataclass
class RAGEvaluationReport:
    """Aggregated RAG quality report."""

    num_cases: int
    faithfulness: float
    answer_relevancy: float
    context_precision: float
    context_recall: float
    citation_accuracy: float
    hallucination_rate: float
    failed_cases: list[dict[str, str]] = field(default_factory=list)


def evaluate_rag(
    db: Session,
    rag_engine: KnowledgeRAG,
    cases: list[RAGCase],
    top_k: int = 5,
) -> RAGEvaluationReport:
    """Run RAG across ground-truth questions and aggregate quality metrics."""
    if not cases:
        return RAGEvaluationReport(
            num_cases=0,
            faithfulness=0.0,
            answer_relevancy=0.0,
            context_precision=0.0,
            context_recall=0.0,
            citation_accuracy=0.0,
            hallucination_rate=0.0,
        )

    all_scores: list[dict[str, float]] = []
    failed: list[dict[str, str]] = []

    for case in cases:
        resp = rag_engine.ask(db=db, query=case.query, top_k=top_k)
        scores = compute_rag_metrics(
            response=resp,
            expected_answer=case.expected_answer,
            expected_doc_ids=case.expected_doc_ids,
        )
        all_scores.append(scores)
        if scores["faithfulness"] < 0.5 or scores["citation_accuracy"] < 0.8:
            failed.append({"query": case.query, "answer": resp.answer[:200]})

    n = len(all_scores)
    return RAGEvaluationReport(
        num_cases=n,
        faithfulness=round(sum(s["faithfulness"] for s in all_scores) / n, 4),
        answer_relevancy=round(sum(s["answer_relevancy"] for s in all_scores) / n, 4),
        context_precision=round(sum(s["context_precision"] for s in all_scores) / n, 4),
        context_recall=round(sum(s["context_recall"] for s in all_scores) / n, 4),
        citation_accuracy=round(sum(s["citation_accuracy"] for s in all_scores) / n, 4),
        hallucination_rate=round(sum(s["hallucination_rate"] for s in all_scores) / n, 4),
        failed_cases=failed,
    )
