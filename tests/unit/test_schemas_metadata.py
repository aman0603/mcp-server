"""Unit tests for request/response schema and metadata validation."""

from __future__ import annotations

import pytest
from pydantic import ValidationError

from backend.api.schemas import (
    ClassifyRequest,
    ClusterRequest,
    RAGRequest,
    SearchRequest,
)


def test_search_request_defaults():
    request = SearchRequest(query="retention policy")

    assert request.top_k == 10
    assert request.mode == "hybrid"
    assert request.author is None


def test_search_request_rejects_empty_query():
    with pytest.raises(ValidationError):
        SearchRequest(query="")


def test_search_request_rejects_unknown_mode():
    with pytest.raises(ValidationError):
        SearchRequest(query="policy", mode="magic")


def test_search_request_rejects_out_of_range_top_k():
    with pytest.raises(ValidationError):
        SearchRequest(query="policy", top_k=0)
    with pytest.raises(ValidationError):
        SearchRequest(query="policy", top_k=500)


def test_rag_request_defaults():
    request = RAGRequest(query="What is the retention policy?")

    assert request.top_k == 5
    assert request.author is None
    assert request.category is None


def test_rag_request_requires_query():
    with pytest.raises(ValidationError):
        RAGRequest(query="")


def test_classify_request_allows_text_only():
    request = ClassifyRequest(text="This describes an encryption standard.")

    assert request.document_id is None
    assert request.update_document is False


def test_classify_request_min_cluster_validation():
    with pytest.raises(ValidationError):
        ClusterRequest(min_cluster_size=0)


def test_cluster_request_accepts_valid_min_cluster_size():
    assert ClusterRequest(min_cluster_size=3).min_cluster_size == 3
