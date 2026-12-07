"""Unit tests for document extraction across all supported formats."""

from __future__ import annotations

import io

import pytest
from docx import Document as DocxDocument

from backend.extraction.extractors import (
    SUPPORTED_EXTENSIONS,
    UnsupportedFileTypeError,
    extract_document,
)


def _build_pdf_bytes(text: str = "Hello PDF") -> bytes:
    content = f"BT /F1 12 Tf 20 100 Td ({text}) Tj ET"
    objects = [
        b"<< /Type /Catalog /Pages 2 0 R >>",
        b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>",
        b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 300 300] "
        b"/Contents 4 0 R /Resources << /Font << /F1 5 0 R >> >> >>",
        f"<< /Length {len(content)} >>\nstream\n{content}\nendstream".encode("ascii"),
        b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>",
    ]
    out = io.BytesIO()
    out.write(b"%PDF-1.4\n")
    offsets = []
    for idx, obj in enumerate(objects, start=1):
        offsets.append(out.tell())
        out.write(f"{idx} 0 obj\n".encode("ascii") + obj + b"\nendobj\n")
    xref_pos = out.tell()
    out.write(f"xref\n0 {len(objects) + 1}\n".encode("ascii"))
    out.write(b"0000000000 65535 f \n")
    for offset in offsets:
        out.write(f"{offset:010d} 00000 n \n".encode("ascii"))
    out.write(
        f"trailer\n<< /Size {len(objects) + 1} /Root 1 0 R >>\nstartxref\n{xref_pos}\n%%EOF".encode(
            "ascii"
        )
    )
    return out.getvalue()


def test_txt_extraction_returns_text_and_metadata():
    raw = b"# Retention Policy\n\nKeep customer records for 24 months.\n"
    doc = extract_document(raw, "policy.txt")

    assert doc.file_type == "txt"
    assert "Keep customer records for 24 months." in doc.text
    assert doc.title == "Retention Policy"
    assert doc.metadata["line_count"] == 2


def test_markdown_uses_txt_extractor():
    doc = extract_document(b"# Title\n\nBody text", "readme.md")

    assert doc.file_type == "txt"
    assert doc.title == "Title"


def test_csv_extraction_flattens_rows():
    raw = b"name,role\nana,engineer\nbo,analyst\n"
    doc = extract_document(raw, "people.csv")

    assert doc.file_type == "csv"
    assert "name: ana" in doc.text
    assert "role: analyst" in doc.text
    assert doc.metadata["columns"] == ["name", "role"]
    assert doc.metadata["row_count"] == 2


def test_docx_extraction_includes_paragraphs_and_tables():
    doc = DocxDocument()
    doc.core_properties.title = "Architecture Review"
    doc.core_properties.author = "PlatformTeam"
    doc.add_paragraph("System design overview")
    table = doc.add_table(rows=1, cols=2)
    table.rows[0].cells[0].text = "Service"
    table.rows[0].cells[1].text = "Latency"
    buffer = io.BytesIO()
    doc.save(buffer)

    extracted = extract_document(buffer.getvalue(), "architecture.docx")

    assert extracted.file_type == "docx"
    assert "System design overview" in extracted.text
    assert "Service | Latency" in extracted.text
    assert extracted.title == "Architecture Review"
    assert extracted.author == "PlatformTeam"
    assert extracted.metadata["table_count"] == 1


def test_pdf_extraction_reads_page_text():
    doc = extract_document(_build_pdf_bytes("Quarterly revenue report"), "report.pdf")

    assert doc.file_type == "pdf"
    assert "Quarterly revenue report" in doc.text
    assert doc.metadata["page_count"] == 1


def test_unsupported_extension_raises():
    with pytest.raises(UnsupportedFileTypeError) as exc:
        extract_document(b"binary", "malware.exe")

    assert ".exe" in str(exc.value)


def test_unsupported_extension_lists_supported_types():
    with pytest.raises(UnsupportedFileTypeError) as exc:
        extract_document(b"binary", "archive.zip")

    message = str(exc.value)
    for ext in sorted(SUPPORTED_EXTENSIONS):
        assert ext in message


def test_empty_txt_produces_empty_text():
    doc = extract_document(b"   \n  ", "empty.txt")

    assert doc.text == ""
    assert doc.metadata["line_count"] == 0


def test_non_utf8_bytes_fall_back_to_latin1():
    doc = extract_document(b"caf\xe9 policy", "latin.txt")

    assert "caf" in doc.text
    assert doc.file_type == "txt"


def test_csv_without_rows_has_zero_row_count():
    doc = extract_document(b"a,b\n", "empty.csv")

    assert doc.metadata["row_count"] == 0
    assert doc.metadata["columns"] == ["a", "b"]
