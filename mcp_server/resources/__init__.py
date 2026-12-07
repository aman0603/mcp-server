"""MCP resources exposing read-only knowledge base views."""

from mcp_server.resources.knowledge import (
    resource_document_detail,
    resource_list_documents,
    resource_stats,
)

__all__ = [
    "resource_document_detail",
    "resource_list_documents",
    "resource_stats",
]
