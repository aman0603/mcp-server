# Enterprise Knowledge Server

MCP-based enterprise knowledge retrieval platform: hybrid semantic + lexical
search, document intelligence (similarity, duplicate detection, clustering,
classification) and grounded RAG with verifiable citations, exposed through a
REST API and an MCP server.

## Layout

```
backend/           core services (ingestion, retrieval, nlp, clustering,
                   classification, evaluation, security, api)
mcp_server/        Model Context Protocol server (tools + resources over stdio)
frontend/          React + TypeScript web UI (Vite + Nginx)
scripts/           bench.py, run_tests.py, run_load_test.py, build_dashboard.py
tests/             unit, integration, e2e, mcp, security, perf suites
docs/              PROJECT_DESIGN.md, TESTING.md
docker-compose.yml full-stack deployment (Postgres, Qdrant, Redis, Celery, API, UI)
```

## Quick start

### Local development

```bash
.venv/bin/python -m pip install -e ".[dev,postgres]"
.venv/bin/python -m uvicorn backend.api.main:app --port 8000
cd frontend && npm install && npm run dev   # http://localhost:5173
```

### Full Docker Compose stack

```bash
docker compose up --build -d   # Frontend on :3000, API on :8000, Qdrant on :6333
```

### LLM providers for RAG answers

Set `LLM_PROVIDER` to `none` (default, extractive answers), `openai`, `google` or `openrouter`,
plus that provider's key. `LLM_MODEL` overrides the provider's default model.

| `LLM_PROVIDER` | Key | Default model | Endpoint |
| --- | --- | --- | --- |
| `openai` | `OPENAI_API_KEY` | `gpt-4o-mini` | `https://api.openai.com/v1` |
| `google` | `GOOGLE_API_KEY` (AI Studio) | `gemini-2.5-flash` | Gemini's OpenAI-compatible endpoint (beta) |
| `openrouter` | `OPENROUTER_API_KEY` | `openai/gpt-4o-mini` | `https://openrouter.ai/api/v1` (model ids are `<org>/<model>`) |

Example: `LLM_PROVIDER=openrouter`, `OPENROUTER_API_KEY=...`, `LLM_MODEL=anthropic/claude-sonnet-4.6`.
Without the selected provider's key, RAG falls back to the extractive answer.

### Connecting to Claude Desktop / Claude Code (MCP)

```json
{
  "mcpServers": {
    "enterprise-knowledge": {
      "command": "/path/to/enterprise-knowledge-server/.venv/bin/python",
      "args": ["-m", "mcp_server.server"],
      "cwd": "/path/to/enterprise-knowledge-server"
    }
  }
}
```

## Testing & benchmarking

Full guide: [`docs/TESTING.md`](docs/TESTING.md).

```bash
.venv/bin/python scripts/run_tests.py --suite all --coverage   # full suite
.venv/bin/python scripts/bench.py run --label baseline          # AI benchmark
.venv/bin/python scripts/bench.py compare baseline candidate    # delta table
.venv/bin/python scripts/run_load_test.py --users 25 --duration 60s
.venv/bin/python scripts/build_dashboard.py                     # results/dashboard.html
```

## Measured results

Recorded on this machine (2026-12-07, Python 3.13, 12-document evaluation corpus).
Every number below comes from a real run; regenerate with the commands above and
compare against the saved runs in `backend/evaluation/reports/runs/`.

### Test suite

| Scope | Result |
| --- | --- |
| Unit / integration / e2e / MCP / security / perf | 244 passed, 0 failed, 0 skipped (48 s) |
| Line coverage (`backend`, `mcp_server`) | 86.1% (branch 76.7%) |
| Lint / types | ruff clean, mypy clean (59 files) |

### AI benchmark — baseline vs tuned variants

| Metric | baseline | tuned variant | delta |
| --- | --- | --- | --- |
| hybrid NDCG@10 | 0.9338 | 0.9900 (`--reranker lexical`) | +6.0% |
| reranked NDCG@10 | 0.9338 | 0.9900 (`--reranker lexical`) | +6.0% |
| classification macro F1 | 0.8222 | 1.0000 (`--embedding-provider sentence-transformers`) | +21.6% |
| similarity Spearman | 0.8264 | 0.7186 (`--embedding-provider sentence-transformers`) | −13.0% |
| duplicate pair F1 | 0.4000 | 0.5882 (`--duplicate-threshold 0.85`) | +47.1% |
| duplicate relation accuracy | 0.7000 | 1.0000 (`--duplicate-threshold 0.85`) | +42.9% |
| abstention accuracy | 0.5000 | 0.9000 (`--abstention-min-overlap 0.2`) | +80.0% |
| abstention false-answer rate | 0.5000 | 0.1000 (`--abstention-min-overlap 0.2`) | −80.0% |
| RAG faithfulness | 1.0000 | 0.8000 (`--abstention-min-overlap 0.2`) | −20.0% |
| citation precision | 0.3021 | 0.3229 (`--embedding-provider sentence-transformers`) | +6.9% |
| search p95 latency | 1.24 ms | 1.19 ms (`--duplicate-threshold 0.85`) | −4.0% |
| search throughput | 988 rps | 1026 rps (`--abstention-min-overlap 0.2`) | +3.8% |
| MCP tool success rate | 1.0000 | 1.0000 | same |

Regression gates live in `backend/evaluation/thresholds.json`; `scripts/bench.py gate
baseline` reports **9/9 PASS**. Chunk-size sweep (`--chunk-size 400 --chunk-overlap 60`)
was neutral on every quality metric and is not a recommended default.

### Load test (25 users, 30 s, mixed read/upload/search/RAG)

1620 requests, 0 failures.

| Endpoint | Requests | Failures | p50 | p95 | p99 | rps |
| --- | --- | --- | --- | --- | --- | --- |
| `GET /api/v1/documents` | 158 | 0 | 23 ms | 320 ms | 510 ms | 5.29 |
| `POST /api/v1/documents/upload` | 172 | 0 | 37 ms | 260 ms | 450 ms | 5.76 |
| `POST /api/v1/rag/ask` | 374 | 0 | 65 ms | 550 ms | 630 ms | 12.52 |
| `POST /api/v1/search` | 916 | 0 | 63 ms | 550 ms | 650 ms | 30.65 |

Server-side resources during the run: CPU 110.3% mean / 235.9% peak, RSS 314.3 MB mean /
330.1 MB peak. The first load-test run exposed SQLAlchemy pool exhaustion
(`QueuePool limit of size 5 overflow 10`); the engine now uses
`pool_size=20, max_overflow=20, pool_timeout=30` (`backend/db/session.py`), which
removed the timeouts and roughly doubled served throughput. The load test also
captures server stderr to `results/load_test_server.log` so future 5xx responses can
be traced to their root cause.

