"""Pydantic request and response schemas for the REST API."""

from __future__ import annotations

from datetime import datetime
from typing import Any

from pydantic import BaseModel, Field


class DocumentOut(BaseModel):
    id: str
    filename: str
    file_type: str
    content_hash: str
    title: str | None = None
    author: str | None = None
    category: str | None = None
    source: str | None = None
    char_count: int
    chunk_count: int
    status: str
    metadata_json: dict[str, Any] = Field(default_factory=dict)
    created_at: datetime


class IngestResponse(BaseModel):
    document: DocumentOut
    is_exact_duplicate: bool
    duplicate_of_id: str | None = None


class SearchRequest(BaseModel):
    query: str = Field(..., min_length=1)
    top_k: int = Field(default=10, ge=1, le=50)
    mode: str = Field(default="hybrid", pattern="^(hybrid|semantic|keyword)$")
    author: str | None = None
    category: str | None = None
    source: str | None = None
    document_id: str | None = None


class SearchHitOut(BaseModel):
    chunk_id: str
    document_id: str
    filename: str
    title: str | None = None
    author: str | None = None
    category: str | None = None
    source: str | None = None
    chunk_index: int
    text: str
    score: float
    vector_score: float | None = None
    bm25_score: float | None = None


class SearchResponse(BaseModel):
    query: str
    mode: str
    total: int
    results: list[SearchHitOut]


class SimilarDocumentOut(BaseModel):
    document_id: str
    filename: str
    title: str | None = None
    category: str | None = None
    author: str | None = None
    similarity: float


class DuplicatePairOut(BaseModel):
    doc_a_id: str
    doc_a_filename: str
    doc_b_id: str
    doc_b_filename: str
    similarity: float
    duplicate_type: str


class DuplicateResponse(BaseModel):
    exact_duplicates: list[DuplicatePairOut]
    near_duplicates: list[DuplicatePairOut]


class ClusterRequest(BaseModel):
    min_cluster_size: int = Field(default=2, ge=2, le=50)


class ClusteredDocOut(BaseModel):
    document_id: str
    filename: str
    title: str | None = None
    category: str | None = None


class ClusterInfoOut(BaseModel):
    cluster_id: int
    label: str
    keywords: list[str]
    documents: list[ClusteredDocOut]


class ClusteringResponse(BaseModel):
    total_documents: int
    clusters: list[ClusterInfoOut]
    noise_documents: list[ClusteredDocOut]


class ClassifyRequest(BaseModel):
    document_id: str | None = None
    text: str | None = None
    candidate_categories: list[str] | None = None
    update_document: bool = False


class CategoryScoreOut(BaseModel):
    category: str
    score: float


class ClassificationResponse(BaseModel):
    predicted_category: str
    confidence: float
    scores: list[CategoryScoreOut]


class RAGRequest(BaseModel):
    query: str = Field(..., min_length=1)
    top_k: int = Field(default=5, ge=1, le=20)
    author: str | None = None
    category: str | None = None
    source: str | None = None


class CitationOut(BaseModel):
    citation_id: int
    document_id: str
    filename: str
    title: str | None = None
    chunk_index: int
    excerpt: str
    score: float


class RAGResponseOut(BaseModel):
    query: str
    answer: str
    citations: list[CitationOut]
    model_used: str


class EvalCaseIn(BaseModel):
    query: str
    expected_doc_ids: list[str]


class EvalRequest(BaseModel):
    k: int = Field(default=5, ge=1, le=50)
    mode: str = Field(default="hybrid", pattern="^(hybrid|semantic|keyword)$")
    cases: list[EvalCaseIn]
