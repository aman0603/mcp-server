"""Text and metadata extraction for PDF, DOCX, TXT, and CSV files."""

from backend.extraction.extractors import (
    ExtractedDocument,
    UnsupportedFileTypeError,
    extract_document,
)

__all__ = ["ExtractedDocument", "UnsupportedFileTypeError", "extract_document"]
