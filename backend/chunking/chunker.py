"""Sentence- and paragraph-aware overlapping text chunker."""

from __future__ import annotations

import re
from dataclasses import dataclass


@dataclass
class TextChunk:
    """A contiguous slice of a document's text."""

    chunk_index: int
    text: str
    start_char: int
    end_char: int
    token_count: int


_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+|\n{2,}")


def _estimate_tokens(text: str) -> int:
    return max(1, len(text.split()))


def chunk_text(
    text: str,
    chunk_size: int = 800,
    chunk_overlap: int = 120,
) -> list[TextChunk]:
    """Split text into overlapping chunks preserving sentence/paragraph boundaries."""
    cleaned = text.strip()
    if not cleaned:
        return []

    if chunk_size <= 0:
        raise ValueError("chunk_size must be positive")
    if chunk_overlap < 0 or chunk_overlap >= chunk_size:
        raise ValueError("chunk_overlap must be >= 0 and < chunk_size")

    if len(cleaned) <= chunk_size:
        return [
            TextChunk(
                chunk_index=0,
                text=cleaned,
                start_char=0,
                end_char=len(cleaned),
                token_count=_estimate_tokens(cleaned),
            )
        ]

    # Split into natural segments first
    raw_segments = [s.strip() for s in _SENTENCE_SPLIT_RE.split(cleaned) if s.strip()]
    chunks: list[TextChunk] = []
    current_parts: list[str] = []
    current_len = 0
    cursor = 0

    def _flush(parts: list[str], start_pos: int) -> None:
        joined = " ".join(parts).strip()
        if not joined:
            return
        chunks.append(
            TextChunk(
                chunk_index=len(chunks),
                text=joined,
                start_char=start_pos,
                end_char=start_pos + len(joined),
                token_count=_estimate_tokens(joined),
            )
        )

    for seg in raw_segments:
        # Handle single segment longer than chunk_size by hard-slicing with overlap
        if len(seg) > chunk_size:
            if current_parts:
                _flush(current_parts, cursor)
                cursor += current_len
                current_parts = []
                current_len = 0

            step = chunk_size - chunk_overlap
            for offset in range(0, len(seg), step):
                slice_text = seg[offset : offset + chunk_size].strip()
                if slice_text:
                    chunks.append(
                        TextChunk(
                            chunk_index=len(chunks),
                            text=slice_text,
                            start_char=cursor + offset,
                            end_char=cursor + offset + len(slice_text),
                            token_count=_estimate_tokens(slice_text),
                        )
                    )
                if offset + chunk_size >= len(seg):
                    break
            cursor += len(seg) + 1
            continue

        projected = current_len + (1 if current_parts else 0) + len(seg)
        if projected <= chunk_size:
            current_parts.append(seg)
            current_len = projected
        else:
            _flush(current_parts, cursor)
            # Carry over trailing segments that fit within chunk_overlap
            overlap_parts: list[str] = []
            overlap_len = 0
            for part in reversed(current_parts):
                add_len = len(part) + (1 if overlap_parts else 0)
                if overlap_len + add_len <= chunk_overlap:
                    overlap_parts.insert(0, part)
                    overlap_len += add_len
                else:
                    break
            cursor = max(0, cursor + current_len - overlap_len)
            current_parts = overlap_parts + [seg]
            current_len = sum(len(p) for p in current_parts) + max(0, len(current_parts) - 1)

    if current_parts:
        _flush(current_parts, cursor)

    return chunks
