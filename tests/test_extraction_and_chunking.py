"""Tests for document extraction and text chunking."""

from __future__ import annotations

import io

import pytest
from docx import Document as DocxDocument

from backend.chunking.chunker import chunk_text
from backend.extraction.extractors import UnsupportedFileTypeError, extract_document


def test_extract_txt_and_markdown():
    raw = b"# Privacy Policy\n\nCustomer personal data is encrypted at rest."
    doc = extract_document(raw, "privacy.md")
    assert doc.file_type == "txt"
    assert doc.title == "Privacy Policy"
    assert "encrypted at rest" in doc.text


def test_extract_csv():
    raw = b"name,department,role\nAlice,Security,Lead\nBob,Engineering,Staff"
    doc = extract_document(raw, "team.csv")
    assert doc.file_type == "csv"
    assert doc.metadata["row_count"] == 2
    assert "Alice" in doc.text
    assert "Security" in doc.text


def test_extract_docx():
    buf = io.BytesIO()
    d = DocxDocument()
    d.core_properties.title = "Incident Response Plan"
    d.core_properties.author = "SecOps"
    d.add_paragraph("All security incidents must be reported within 1 hour.")
    d.save(buf)

    extracted = extract_document(buf.getvalue(), "incident.docx")
    assert extracted.file_type == "docx"
    assert extracted.title == "Incident Response Plan"
    assert extracted.author == "SecOps"
    assert "reported within 1 hour" in extracted.text


def test_extract_unsupported_extension():
    with pytest.raises(UnsupportedFileTypeError):
        extract_document(b"binary", "archive.zip")


def test_chunk_text_overlap_and_boundaries():
    text = (
        "First sentence about data governance. "
        "Second sentence about encryption standards. "
        "Third sentence about access control policies. "
        "Fourth sentence about incident response procedures. "
        "Fifth sentence about annual compliance audits."
    )
    chunks = chunk_text(text, chunk_size=90, chunk_overlap=30)
    assert len(chunks) >= 2
    assert all(c.token_count > 0 for c in chunks)
    assert [c.chunk_index for c in chunks] == list(range(len(chunks)))
