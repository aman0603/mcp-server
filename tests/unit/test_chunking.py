"""Unit tests for the text chunker including boundary and validation cases."""

from __future__ import annotations

import pytest

from backend.chunking.chunker import chunk_text


def test_empty_text_returns_no_chunks():
    assert chunk_text("   ") == []
    assert chunk_text("") == []


def test_short_text_becomes_single_chunk():
    chunks = chunk_text("Short policy text.", chunk_size=800, chunk_overlap=100)

    assert len(chunks) == 1
    assert chunks[0].chunk_index == 0
    assert chunks[0].text == "Short policy text."
    assert chunks[0].start_char == 0
    assert chunks[0].end_char == len("Short policy text.")
    assert chunks[0].token_count == 3


def test_long_text_is_split_into_multiple_ordered_chunks():
    text = " ".join(f"Sentence number {i} about data retention." for i in range(80))

    chunks = chunk_text(text, chunk_size=300, chunk_overlap=50)

    assert len(chunks) > 1
    assert [c.chunk_index for c in chunks] == list(range(len(chunks)))
    assert all(c.text.strip() for c in chunks)
    assert all(c.token_count >= 1 for c in chunks)


def test_chunk_positions_are_monotonic():
    text = " ".join(f"Token {i}" for i in range(200))

    chunks = chunk_text(text, chunk_size=200, chunk_overlap=40)

    starts = [c.start_char for c in chunks]
    ends = [c.end_char for c in chunks]
    assert starts == sorted(starts)
    assert ends == sorted(ends)
    assert all(e > s for s, e in zip(starts, ends, strict=True))


def test_overlap_repeats_content_between_adjacent_chunks():
    text = " ".join(f"word{i}" for i in range(300))

    chunks = chunk_text(text, chunk_size=150, chunk_overlap=60)

    assert len(chunks) >= 2
    overlap_size = 60
    assert chunks[1].text[:overlap_size] == chunks[0].text[-overlap_size:]


def test_zero_overlap_is_allowed():
    text = " ".join(f"word{i}" for i in range(120))

    chunks = chunk_text(text, chunk_size=100, chunk_overlap=0)

    assert len(chunks) >= 2


def test_invalid_chunk_size_raises():
    with pytest.raises(ValueError, match="chunk_size must be positive"):
        chunk_text("some text", chunk_size=0)


def test_overlap_must_be_smaller_than_chunk_size():
    with pytest.raises(ValueError, match="chunk_overlap must be"):
        chunk_text("some text", chunk_size=100, chunk_overlap=100)


def test_negative_overlap_raises():
    with pytest.raises(ValueError, match="chunk_overlap must be"):
        chunk_text("some text", chunk_size=100, chunk_overlap=-1)


def test_paragraph_boundaries_are_preserved():
    text = "First paragraph about encryption.\n\nSecond paragraph about retention."

    chunks = chunk_text(text, chunk_size=200, chunk_overlap=20)

    assert len(chunks) == 1
    assert "First paragraph about encryption." in chunks[0].text
    assert "Second paragraph about retention." in chunks[0].text


def test_single_oversized_sentence_is_hard_sliced():
    text = "x" * 1000

    chunks = chunk_text(text, chunk_size=300, chunk_overlap=50)

    assert len(chunks) >= 3
    assert all(len(c.text) <= 300 for c in chunks)
