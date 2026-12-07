"""MCP protocol tests: initialization, discovery, schemas, calls, errors, concurrency."""

from __future__ import annotations

import asyncio
import os
from pathlib import Path
from typing import Any

import pytest

from backend.config import Settings
from backend.embeddings.provider import HashingEmbeddingProvider
from backend.ingestion.pipeline import IngestionPipeline
from backend.retrieval.qdrant_store import QdrantVectorStore

pytestmark = pytest.mark.mcp

PROJECT_ROOT = Path(__file__).resolve().parents[2]

MCP_TOOL_NAMES = {
    "search_documents",
    "find_similar_documents",
    "cluster_documents",
    "classify_document",
    "detect_duplicates",
    "ask_knowledge_base",
    "get_document_metadata",
    "ingest_document",
    "list_documents",
}


@pytest.fixture()
def mcp_environment(tmp_path: Path, qdrant_server_url: str) -> dict[str, str]:
    """Environment for a real MCP server subprocess backed by isolated storage."""
    workspace = tmp_path / "mcp"
    workspace.mkdir(parents=True, exist_ok=True)
    env = dict(os.environ)
    env.update(
        {
            "DATABASE_URL": f"sqlite:///{workspace / 'knowledge.db'}",
            "QDRANT_URL": qdrant_server_url,
            "QDRANT_LOCATION": "",
            "QDRANT_COLLECTION": "mcp_chunks",
            "EMBEDDING_PROVIDER": "hashing",
            "EMBEDDING_MODEL": "hashing-384",
            "EMBEDDING_DIMENSION": "384",
            "CHUNK_SIZE": "300",
            "CHUNK_OVERLAP": "50",
            "LLM_PROVIDER": "none",
            "PYTHONPATH": str(PROJECT_ROOT),
        }
    )
    return env


@pytest.fixture()
def seeded_mcp_corpus(mcp_environment: dict[str, str], qdrant_server_url: str) -> dict[str, str]:
    """Seed the isolated SQLite + shared Qdrant store used by the MCP server."""
    settings = Settings(
        database_url=mcp_environment["DATABASE_URL"],
        qdrant_url=qdrant_server_url,
        qdrant_collection="mcp_chunks",
        embedding_provider="hashing",
        embedding_dimension=384,
        chunk_size=300,
        chunk_overlap=50,
    )
    store = QdrantVectorStore(
        collection_name="mcp_chunks",
        dimension=384,
        url=qdrant_server_url,
    )
    pipeline = IngestionPipeline(
        vector_store=store,
        embedder=HashingEmbeddingProvider(dimension=384),
        settings=settings,
    )

    from sqlalchemy import create_engine
    from sqlalchemy.orm import sessionmaker

    from backend.db.models import Base

    engine = create_engine(settings.database_url, future=True)
    Base.metadata.create_all(bind=engine)
    Session = sessionmaker(bind=engine, autoflush=False, autocommit=False, expire_on_commit=False)

    mapping: dict[str, str] = {}
    with Session() as db:
        for filename, text in [
            (
                "gdpr_policy.txt",
                "Customer personal data must be encrypted at rest using AES-256 and processed with consent.",
            ),
            (
                "retention_policy.txt",
                "Customer records are retained for 7 years and PII is purged afterwards.",
            ),
        ]:
            result = pipeline.ingest_bytes(
                db=db,
                raw_bytes=text.encode("utf-8"),
                filename=filename,
                category="Policy & Compliance",
                allow_duplicate=False,
            )
            mapping[filename] = result.document.id
    return mapping


def _server_params(env: dict[str, str]):
    from mcp import StdioServerParameters

    return StdioServerParameters(
        command=str(PROJECT_ROOT / ".venv" / "bin" / "python"),
        args=["-m", "mcp_server.server"],
        env=env,
    )


def _payload(result) -> dict[str, Any]:
    """Unwrap the structured content returned by the MCP SDK."""
    content = result.structured_content or {}
    if isinstance(content, dict) and set(content.keys()) == {"result"}:
        return content["result"]
    return content


def _run_mcp_scenario(env: dict[str, str], scenario) -> Any:
    """Run an async scenario against a live MCP server subprocess."""
    from mcp import ClientSession
    from mcp.client.stdio import stdio_client

    async def _runner():
        async with stdio_client(_server_params(env)) as (read, write):
            async with ClientSession(read, write) as session:
                await session.initialize()
                return await scenario(session)

    return asyncio.run(_runner())


def test_server_initializes_and_reports_identity(mcp_environment):
    async def scenario(session):
        return await session.initialize()

    result = _run_mcp_scenario(mcp_environment, scenario)

    assert result.server_info.name == "enterprise-knowledge-server"
    assert result.instructions


def test_client_can_connect_and_list_tools(mcp_environment):
    async def scenario(session):
        return await session.list_tools()

    tools = _run_mcp_scenario(mcp_environment, scenario).tools

    assert {tool.name for tool in tools} >= MCP_TOOL_NAMES


def test_tool_input_schemas_are_exposed(mcp_environment):
    async def scenario(session):
        return await session.list_tools()

    tools = {tool.name: tool for tool in _run_mcp_scenario(mcp_environment, scenario).tools}

    search_schema = tools["search_documents"].input_schema
    assert search_schema["type"] == "object"
    assert "query" in search_schema["properties"]
    assert search_schema["properties"]["query"]["type"] == "string"
    assert search_schema["required"] == ["query"]

    ingest_schema = tools["ingest_document"].input_schema
    assert set(ingest_schema["required"]) == {"filename", "content"}


def test_tool_call_returns_structured_response(mcp_environment, seeded_mcp_corpus):
    async def scenario(session):
        return await session.call_tool(
            "search_documents", {"query": "encryption standard", "top_k": 3}
        )

    result = _run_mcp_scenario(mcp_environment, scenario)

    assert result.is_error is not True
    payload = _payload(result)
    assert payload is not None
    assert "results" in payload
    assert payload["total"] >= 1


def test_tool_call_with_invalid_arguments_returns_error(mcp_environment):
    async def scenario(session):
        return await session.call_tool("search_documents", {"query": ""})

    result = _run_mcp_scenario(mcp_environment, scenario)

    assert result.is_error is True


def test_tool_call_with_missing_required_argument_returns_error(mcp_environment):
    async def scenario(session):
        return await session.call_tool("search_documents", {})

    result = _run_mcp_scenario(mcp_environment, scenario)

    assert result.is_error is True


def test_unknown_tool_returns_error(mcp_environment):
    async def scenario(session):
        return await session.call_tool("does_not_exist", {})

    result = _run_mcp_scenario(mcp_environment, scenario)

    assert result.is_error is True


def test_ingest_then_metadata_round_trip(mcp_environment):
    async def scenario(session):
        ingest = await session.call_tool(
            "ingest_document",
            {"filename": "new_policy.txt", "content": "A new policy about encryption standards."},
        )
        document_id = _payload(ingest)["document_id"]
        metadata = await session.call_tool("get_document_metadata", {"document_id": document_id})
        return ingest, metadata

    ingest, metadata = _run_mcp_scenario(mcp_environment, scenario)

    assert _payload(ingest)["status"] == "indexed"
    assert _payload(metadata)["filename"] == "new_policy.txt"
    assert _payload(metadata)["chunk_count"] >= 1


def test_metadata_tool_reports_unknown_document_as_error(mcp_environment):
    async def scenario(session):
        return await session.call_tool("get_document_metadata", {"document_id": "missing"})

    result = _run_mcp_scenario(mcp_environment, scenario)

    assert result.is_error is True


def test_ask_knowledge_base_returns_citations(mcp_environment, seeded_mcp_corpus):
    async def scenario(session):
        return await session.call_tool(
            "ask_knowledge_base", {"query": "How is customer data encrypted?", "top_k": 3}
        )

    result = _run_mcp_scenario(mcp_environment, scenario)

    payload = _payload(result)
    assert payload["answer"]
    assert isinstance(payload["citations"], list)


def test_concurrent_tool_calls_are_served(mcp_environment, seeded_mcp_corpus):
    async def scenario(session):
        calls = [
            session.call_tool("search_documents", {"query": "encryption", "top_k": 2})
            for _ in range(5)
        ]
        return await asyncio.gather(*calls)

    results = _run_mcp_scenario(mcp_environment, scenario)

    assert len(results) == 5
    assert all(result.is_error is not True for result in results)


def test_classify_and_duplicate_tools_work(mcp_environment, seeded_mcp_corpus):
    async def scenario(session):
        classification = await session.call_tool(
            "classify_document", {"text": "Encryption standards for customer personal data."}
        )
        duplicates = await session.call_tool("detect_duplicates", {"similarity_threshold": 0.9})
        listing = await session.call_tool("list_documents", {"limit": 10})
        return classification, duplicates, listing

    classification, duplicates, listing = _run_mcp_scenario(mcp_environment, scenario)

    assert _payload(classification)["predicted_category"]
    assert "exact_duplicates" in _payload(duplicates)
    assert _payload(listing)["total"] >= 2
