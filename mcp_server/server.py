"""Model Context Protocol server exposing the knowledge base tools."""

from __future__ import annotations

import sys
from pathlib import Path

from mcp.server.mcpserver import MCPServer

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from mcp_server.resources import (  # noqa: E402
    resource_document_detail,
    resource_list_documents,
    resource_stats,
)
from mcp_server.tools import (  # noqa: E402
    tool_ask_knowledge_base,
    tool_classify_document,
    tool_cluster_documents,
    tool_detect_duplicates,
    tool_find_similar_documents,
    tool_get_document_metadata,
    tool_ingest_document,
    tool_list_documents,
    tool_search_documents,
)

SERVER_NAME = "enterprise-knowledge-server"

server = MCPServer(
    name=SERVER_NAME,
    version="0.1.0",
    instructions=(
        "Search, analyse and query the enterprise knowledge base. "
        "Use search_documents for retrieval, ask_knowledge_base for grounded answers "
        "with citations, and the remaining tools for document intelligence."
    ),
)

server.tool(name="search_documents", description=tool_search_documents.__doc__)(tool_search_documents)
server.tool(
    name="find_similar_documents", description=tool_find_similar_documents.__doc__
)(tool_find_similar_documents)
server.tool(name="cluster_documents", description=tool_cluster_documents.__doc__)(tool_cluster_documents)
server.tool(name="classify_document", description=tool_classify_document.__doc__)(tool_classify_document)
server.tool(name="detect_duplicates", description=tool_detect_duplicates.__doc__)(tool_detect_duplicates)
server.tool(
    name="ask_knowledge_base", description=tool_ask_knowledge_base.__doc__
)(tool_ask_knowledge_base)
server.tool(
    name="get_document_metadata", description=tool_get_document_metadata.__doc__
)(tool_get_document_metadata)
server.tool(name="ingest_document", description=tool_ingest_document.__doc__)(tool_ingest_document)
server.tool(name="list_documents", description=tool_list_documents.__doc__)(tool_list_documents)

server.resource("knowledge://documents", name="documents_catalog", mime_type="application/json")(
    resource_list_documents
)
server.resource(
    "knowledge://documents/{document_id}",
    name="document_detail",
    mime_type="application/json",
)(resource_document_detail)
server.resource("knowledge://stats", name="knowledge_stats", mime_type="application/json")(
    resource_stats
)


def main() -> None:
    """Run the MCP server over stdio."""
    server.run("stdio")


if __name__ == "__main__":
    main()
