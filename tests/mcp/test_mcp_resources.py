"""Tests for MCP read-only resources."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from mcp_server.resources import (
    resource_document_detail,
    resource_list_documents,
    resource_stats,
)
from mcp_server.server import server


def test_mcp_resources_registered():
    resources = server._resource_manager.list_resources()
    templates = server._resource_manager.list_templates()
    uris = {str(r.uri) for r in resources}
    template_uris = {str(t.uri_template) for t in templates}
    assert "knowledge://documents" in uris
    assert "knowledge://stats" in uris
    assert "knowledge://documents/{document_id}" in template_uris


def test_mcp_resource_handlers(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    db_path = tmp_path / "res.db"
    monkeypatch.setenv("DATABASE_URL", f"sqlite:///{db_path}")

    from backend.config import get_settings
    from backend.db import session as db_session

    get_settings.cache_clear()
    engine = db_session.create_db_engine(f"sqlite:///{db_path}")
    db_session.SessionLocal.configure(bind=engine)
    db_session.init_db(engine)

    catalog = json.loads(resource_list_documents())
    assert catalog["count"] == 0
    assert catalog["documents"] == []

    stats = json.loads(resource_stats())
    assert stats["total_documents"] == 0
    assert stats["total_chunks"] == 0

    missing = json.loads(resource_document_detail("does-not-exist"))
    assert "error" in missing
    get_settings.cache_clear()
