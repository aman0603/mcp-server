"""Document text and metadata extractors for supported enterprise formats."""

from __future__ import annotations

import csv
import io
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from docx import Document as DocxDocument
from pypdf import PdfReader


class UnsupportedFileTypeError(ValueError):
    """Raised when attempting to extract an unsupported file format."""


@dataclass
class ExtractedDocument:
    """Normalized output from document extraction."""

    text: str
    file_type: str
    title: str | None = None
    author: str | None = None
    sections: list[str] = field(default_factory=list)
    metadata: dict[str, Any] = field(default_factory=dict)


SUPPORTED_EXTENSIONS = {".pdf", ".docx", ".txt", ".md", ".csv"}


def _extract_pdf(raw_bytes: bytes, filename: str) -> ExtractedDocument:
    reader = PdfReader(io.BytesIO(raw_bytes))
    pages: list[str] = []
    for page in reader.pages:
        page_text = (page.extract_text() or "").strip()
        if page_text:
            pages.append(page_text)

    info: dict[str, Any] = dict(reader.metadata or {})
    title = str(info.get("/Title") or "").strip() or Path(filename).stem
    author = str(info.get("/Author") or "").strip() or None
    return ExtractedDocument(
        text="\n\n".join(pages),
        file_type="pdf",
        title=title,
        author=author,
        sections=pages,
        metadata={"page_count": len(reader.pages)},
    )


def _extract_docx(raw_bytes: bytes, filename: str) -> ExtractedDocument:
    doc = DocxDocument(io.BytesIO(raw_bytes))
    paragraphs = [p.text.strip() for p in doc.paragraphs if p.text and p.text.strip()]
    tables_text: list[str] = []
    for table in doc.tables:
        for row in table.rows:
            cells = [cell.text.strip() for cell in row.cells if cell.text.strip()]
            if cells:
                tables_text.append(" | ".join(cells))

    sections = paragraphs + tables_text
    props = doc.core_properties
    title = (props.title or "").strip() or Path(filename).stem
    author = (props.author or "").strip() or None
    return ExtractedDocument(
        text="\n\n".join(sections),
        file_type="docx",
        title=title,
        author=author,
        sections=sections,
        metadata={"paragraph_count": len(paragraphs), "table_count": len(doc.tables)},
    )


def _extract_txt(raw_bytes: bytes, filename: str) -> ExtractedDocument:
    try:
        text = raw_bytes.decode("utf-8")
    except UnicodeDecodeError:
        text = raw_bytes.decode("latin-1", errors="replace")
    text = text.strip()
    lines = [line.strip() for line in text.splitlines() if line.strip()]
    title = Path(filename).stem
    if lines and lines[0].startswith("# "):
        title = lines[0].lstrip("# ").strip() or title
    return ExtractedDocument(
        text=text,
        file_type="txt",
        title=title,
        sections=[p.strip() for p in text.split("\n\n") if p.strip()],
        metadata={"line_count": len(lines)},
    )


def _extract_csv(raw_bytes: bytes, filename: str) -> ExtractedDocument:
    try:
        decoded = raw_bytes.decode("utf-8")
    except UnicodeDecodeError:
        decoded = raw_bytes.decode("latin-1", errors="replace")

    reader = csv.DictReader(io.StringIO(decoded))
    rows_as_text: list[str] = []
    fieldnames = reader.fieldnames or []
    for idx, row in enumerate(reader, start=1):
        pairs = [f"{k}: {v}" for k, v in row.items() if v is not None and str(v).strip()]
        if pairs:
            rows_as_text.append(f"Row {idx} — " + "; ".join(pairs))

    return ExtractedDocument(
        text="\n".join(rows_as_text),
        file_type="csv",
        title=Path(filename).stem,
        sections=rows_as_text,
        metadata={"columns": fieldnames, "row_count": len(rows_as_text)},
    )


_EXTRACTORS = {
    ".pdf": _extract_pdf,
    ".docx": _extract_docx,
    ".txt": _extract_txt,
    ".md": _extract_txt,
    ".csv": _extract_csv,
}


def extract_document(raw_bytes: bytes, filename: str) -> ExtractedDocument:
    """Extract normalized text and metadata from raw file bytes."""
    ext = Path(filename).suffix.lower()
    extractor = _EXTRACTORS.get(ext)
    if extractor is None:
        raise UnsupportedFileTypeError(
            f"Unsupported file extension '{ext}'. Supported: {sorted(SUPPORTED_EXTENSIONS)}"
        )
    return extractor(raw_bytes, filename)
