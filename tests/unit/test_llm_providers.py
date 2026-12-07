"""LLM provider selection (openai / google / openrouter) and the shared chat-completions call."""

from __future__ import annotations

import json
from types import SimpleNamespace

import httpx
import pytest

from backend.config import Settings
from backend.nlp.rag import KnowledgeRAG

pytestmark = pytest.mark.unit

HITS = [SimpleNamespace(filename="a.txt", chunk_index=0, text="GDPR requires AES-256.")]


def _settings(**kw) -> Settings:
    return Settings(_env_file=None, **kw)


@pytest.mark.parametrize(
    ("provider", "key_field", "base_url", "default_model"),
    [
        ("openai", "openai_api_key", "https://api.openai.com/v1", "gpt-4o-mini"),
        ("google", "google_api_key", "https://generativelanguage.googleapis.com/v1beta/openai", "gemini-2.5-flash"),
        ("openrouter", "openrouter_api_key", "https://openrouter.ai/api/v1", "openai/gpt-4o-mini"),
    ],
)
def test_endpoint_per_provider_with_model_override(provider, key_field, base_url, default_model):
    s = _settings(llm_provider=provider, **{key_field: "k"})
    assert s.llm_endpoint() == (base_url, "k", default_model)
    s = _settings(llm_provider=provider, llm_model="custom/model", **{key_field: "k"})
    assert s.llm_endpoint() == (base_url, "k", "custom/model")


def test_no_endpoint_without_key_or_provider():
    assert _settings(llm_provider="none", openai_api_key="k").llm_endpoint() is None
    assert _settings(llm_provider="google").llm_endpoint() is None  # key missing -> extractive fallback
    assert _settings(llm_provider="openrouter", openai_api_key="k").llm_endpoint() is None  # wrong provider's key


def test_unknown_provider_rejected():
    with pytest.raises(ValueError, match="llm_provider"):
        _settings(llm_provider="gogle")


def _ask_llm(monkeypatch, settings: Settings, response: httpx.Response):
    seen: dict = {}

    def handler(request: httpx.Request) -> httpx.Response:
        seen.update(url=str(request.url), auth=request.headers["authorization"], body=json.loads(request.content))
        return response

    real_client = httpx.Client
    monkeypatch.setattr(httpx, "Client", lambda **kw: real_client(transport=httpx.MockTransport(handler), **kw))
    rag = KnowledgeRAG(retriever=None, settings=settings)  # type: ignore[arg-type]
    return seen, lambda: rag._call_llm("What does GDPR require?", HITS, *settings.llm_endpoint())  # type: ignore[arg-type,misc]


def test_call_sends_bearer_key_model_and_returns_text(monkeypatch):
    s = _settings(llm_provider="openrouter", openrouter_api_key="sk-or", llm_model="anthropic/claude-sonnet-4.6")
    ok = httpx.Response(200, json={"choices": [{"message": {"content": " AES-256 [1] "}}]})
    seen, call = _ask_llm(monkeypatch, s, ok)
    assert call() == "AES-256 [1]"
    assert seen["url"] == "https://openrouter.ai/api/v1/chat/completions"
    assert seen["auth"] == "Bearer sk-or"
    assert seen["body"]["model"] == "anthropic/claude-sonnet-4.6"


@pytest.mark.parametrize(
    "body",
    [
        {"error": {"code": 429, "message": "Rate limit exceeded"}},  # OpenRouter: error with HTTP 200
        {"choices": [{"message": {"content": None}}]},  # Gemini compat: blocked / empty
        {"choices": []},
    ],
)
def test_error_bodies_on_http_200_raise(monkeypatch, body):
    s = _settings(llm_provider="google", google_api_key="g")
    _, call = _ask_llm(monkeypatch, s, httpx.Response(200, json=body))
    with pytest.raises(RuntimeError, match="no answer"):
        call()
