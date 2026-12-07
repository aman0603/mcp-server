"""Zero-shot semantic and optional supervised document classification."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from backend.embeddings.provider import EmbeddingProvider

DEFAULT_CATEGORIES: dict[str, str] = {
    "Policy & Compliance": (
        "corporate policy compliance governance data privacy gdpr retention standards "
        "guidelines rules procedures audit"
    ),
    "Security": (
        "cybersecurity encryption authentication access control incident response "
        "vulnerability firewall soc2 zero trust"
    ),
    "Technical & Engineering": (
        "software architecture api specification deployment database kubernetes microservices "
        "code documentation system design"
    ),
    "Legal & Contracts": (
        "contract agreementnda liability indemnification terms of service intellectual property "
        "licensing legal clause"
    ),
    "Financial": (
        "financial report revenue budget expense forecast quarterly earnings balance sheet "
        "invoice procurement"
    ),
    "Human Resources": (
        "employee handbook onboarding benefits leave policy performance review recruitment "
        "compensation workplace"
    ),
    "Research & Analysis": (
        "research paper study methodology experiment benchmark findings analysis dataset "
        "hypothesis results"
    ),
}


@dataclass
class CategoryScore:
    """Confidence score for a single category."""

    category: str
    score: float


@dataclass
class ClassificationResult:
    """Predicted category and ranked scores for a document."""

    predicted_category: str
    confidence: float
    scores: list[CategoryScore]


class DocumentClassifier:
    """Classifies documents into enterprise categories using semantic similarity."""

    def __init__(
        self,
        embedder: EmbeddingProvider,
        categories: dict[str, str] | None = None,
    ) -> None:
        self.embedder = embedder
        self.categories = categories or DEFAULT_CATEGORIES
        self._label_names = list(self.categories.keys())
        self._label_matrix: np.ndarray | None = None

    def _ensure_label_embeddings(self) -> np.ndarray:
        if self._label_matrix is None:
            descriptions = [
                f"{name}: {desc}" for name, desc in self.categories.items()
            ]
            self._label_matrix = self.embedder.embed_texts(descriptions)
        return self._label_matrix

    def classify_text(
        self,
        text: str,
        candidate_categories: list[str] | None = None,
    ) -> ClassificationResult:
        """Classify arbitrary text into the best matching enterprise category."""
        snippet = text.strip()[:4000]
        if not snippet:
            return ClassificationResult(
                predicted_category="Unclassified",
                confidence=0.0,
                scores=[],
            )

        doc_vec = self.embedder.embed_query(snippet)

        if candidate_categories:
            names = candidate_categories
            label_vecs = self.embedder.embed_texts(
                [self.categories.get(c, c) for c in names]
            )
        else:
            names = self._label_names
            label_vecs = self._ensure_label_embeddings()

        sims = np.dot(label_vecs, doc_vec)
        # Softmax over scaled cosine similarities for interpretable confidence
        exp_scores = np.exp((sims - np.max(sims)) * 10.0)
        probs = exp_scores / np.sum(exp_scores)

        ranked = sorted(
            [
                CategoryScore(category=name, score=round(float(prob), 4))
                for name, prob in zip(names, probs, strict=False)
            ],
            key=lambda x: x.score,
            reverse=True,
        )
        return ClassificationResult(
            predicted_category=ranked[0].category,
            confidence=ranked[0].score,
            scores=ranked,
        )
