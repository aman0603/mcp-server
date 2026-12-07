"""NLP capabilities: similarity, duplicate detection, and grounded RAG."""

from backend.nlp.duplicates import DuplicateGroup, DuplicatePair, detect_duplicates
from backend.nlp.rag import Citation, KnowledgeRAG, RAGResponse
from backend.nlp.similarity import SimilarDocument, find_similar_documents

__all__ = [
    "Citation",
    "DuplicateGroup",
    "DuplicatePair",
    "KnowledgeRAG",
    "RAGResponse",
    "SimilarDocument",
    "detect_duplicates",
    "find_similar_documents",
]
