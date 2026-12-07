"""Unit tests for embedding providers."""

from __future__ import annotations

import numpy as np
import pytest

from backend.config import Settings
from backend.embeddings.provider import (
    EmbeddingProvider,
    HashingEmbeddingProvider,
    SentenceTransformerProvider,
    get_embedding_provider,
)


def test_hashing_provider_returns_normalized_matrix():
    provider = HashingEmbeddingProvider(dimension=64)

    vectors = provider.embed_texts(["data retention policy", "encryption standard"])

    assert vectors.shape == (2, 64)
    assert vectors.dtype == np.float32
    norms = np.linalg.norm(vectors, axis=1)
    assert np.allclose(norms, 1.0, atol=1e-5)


def test_hashing_provider_is_deterministic():
    provider = HashingEmbeddingProvider(dimension=32)

    first = provider.embed_texts(["repeatable text"])
    second = provider.embed_texts(["repeatable text"])

    assert np.array_equal(first, second)


def test_hashing_provider_is_order_sensitive():
    provider = HashingEmbeddingProvider(dimension=64)

    first = provider.embed_texts(["policy retention"])
    second = provider.embed_texts(["retention policy"])

    assert not np.array_equal(first, second)


def test_hashing_provider_handles_empty_input():
    provider = HashingEmbeddingProvider(dimension=16)

    vectors = provider.embed_texts([])

    assert vectors.shape == (0, 16)


def test_hashing_provider_handles_empty_text_without_zero_vector():
    provider = HashingEmbeddingProvider(dimension=16)

    vector = provider.embed_query("")

    assert vector.shape == (16,)
    assert np.isfinite(vector).all()


def test_embed_query_matches_first_row_of_embed_texts():
    provider = HashingEmbeddingProvider(dimension=32)

    batch = provider.embed_texts(["semantic search over enterprise documents"])
    single = provider.embed_query("semantic search over enterprise documents")

    assert np.allclose(batch[0], single, atol=1e-6)


def test_similar_text_scores_higher_than_unrelated_text():
    provider = HashingEmbeddingProvider(dimension=256)

    query = provider.embed_query("customer data retention policy")
    related = provider.embed_query("how long are customer records retained")
    unrelated = provider.embed_query("quarterly revenue and operating expenses")

    related_score = float(np.dot(query, related))
    unrelated_score = float(np.dot(query, unrelated))

    assert related_score > unrelated_score


def test_get_embedding_provider_returns_hashing_provider_for_hashing_config():
    settings = Settings(embedding_provider="hashing", embedding_dimension=64)

    provider = get_embedding_provider(settings)

    assert isinstance(provider, HashingEmbeddingProvider)
    assert provider.dimension == 64


def test_get_embedding_provider_is_cached_per_configuration():
    first = get_embedding_provider(Settings(embedding_provider="hashing", embedding_dimension=64))
    second = get_embedding_provider(Settings(embedding_provider="hashing", embedding_dimension=64))

    assert first is second


def test_sentence_transformer_provider_is_constructible_without_loading_model():
    provider = SentenceTransformerProvider(model_name="all-MiniLM-L6-v2", dimension=384)

    assert isinstance(provider, EmbeddingProvider)
    assert provider.dimension == 384
    assert provider._model is None


def test_abstract_provider_cannot_be_instantiated():
    with pytest.raises(TypeError):
        EmbeddingProvider()  # type: ignore[abstract]
