# Testing & Benchmarking Guide

This project ships a complete automated test and evaluation framework.
Everything below can be executed locally; every number in the reports comes
from an actual executed run — no benchmark result is hardcoded.

---

## 1. Layout

| Path | Purpose |
|---|---|
| `tests/unit/` | Pure unit tests (extraction, chunking, embeddings, metadata, NLP, metrics, rerankers, thresholds) |
| `tests/integration/` | Real infrastructure: FastAPI, SQLAlchemy, PostgreSQL, Qdrant, Redis, Celery, benchmark runner |
| `tests/e2e/` | Full upload → index → search → analyse → cited answer workflow with ground-truth assertions |
| `tests/mcp/` | Real MCP server subprocess driven through the official MCP SDK client |
| `tests/security/` | Authentication, authorization, tenant isolation and input-attack tests |
| `tests/perf/` | Latency characterisation + Locust load scenarios |
| `backend/evaluation/` | AI evaluation framework (datasets, metrics, evaluators, comparison, gates, dashboard) |
| `backend/evaluation/reports/` | Saved benchmark runs (`runs/<label>.json`), `latest.json`, `history.jsonl`, pytest summary |
| `scripts/` | `bench.py`, `run_tests.py`, `run_load_test.py`, `build_dashboard.py` |
| `docker-compose.test.yml` | Disposable PostgreSQL, Redis and Qdrant containers used by integration tests |

---

## 2. Prerequisites

```bash
cd enterprise-knowledge-server
.venv/bin/python -m ensurepip --upgrade      # only once, if pip is missing
.venv/bin/python -m pip install -e ".[dev,postgres]"
```

Real infrastructure for the integration tests (PostgreSQL, Redis, Qdrant):

```bash
docker compose -f docker-compose.test.yml up -d
```

The integration fixtures connect to:

| Service | Default URL | Override |
|---|---|---|
| PostgreSQL | `postgresql+psycopg2://eks:eks@127.0.0.1:55432/eks_test` | `EKS_TEST_POSTGRES_URL` |
| Redis | `redis://127.0.0.1:56379/0` | `EKS_TEST_REDIS_URL` |
| Qdrant | `http://127.0.0.1:56333` | `EKS_TEST_QDRANT_URL` |

When a service is unreachable the affected tests are **skipped with an explicit
reason** (`-ra` shows them); they are never silently skipped and never faked.

---

## 3. Running the suites

```bash
# Everything, with a machine readable summary for the dashboard
.venv/bin/python scripts/run_tests.py --suite all --coverage

# Individual categories
.venv/bin/python -m pytest tests/unit -q
.venv/bin/python -m pytest tests/integration -q
.venv/bin/python -m pytest tests/e2e -q
.venv/bin/python -m pytest tests/mcp -q
.venv/bin/python -m pytest tests/security -q
.venv/bin/python -m pytest tests/perf -q

# By marker (works from anywhere in the project)
.venv/bin/python -m pytest -m unit
.venv/bin/python -m pytest -m "integration or e2e"

# Lint and type checks
.venv/bin/python -m ruff check backend tests mcp_server scripts
```

Markers are declared in `pyproject.toml`: `unit`, `integration`, `e2e`, `mcp`,
`security`, `perf`, `llm`.

### Expensive LLM evaluations

LLM-backed evaluations are marked `llm` and are **excluded from the default
suite**. Run them explicitly when an API key is available:

```bash
export OPENAI_API_KEY=...
.venv/bin/python -m pytest -m llm
```

The deterministic (extractive) evaluation path runs without any key.

---

## 4. AI evaluation framework

Datasets live in `backend/evaluation/datasets/` and are versioned by
`backend/evaluation/datasets/manifest.json`, which stores a SHA-256 checksum
per file. Every benchmark run verifies the checksums before measuring, so an
edited dataset can never silently change a score.

| Dataset | Purpose |
|---|---|
| `corpus.jsonl` | 12 enterprise documents with category and cluster labels |
| `retrieval.jsonl` | 8 labelled retrieval queries |
| `similarity.jsonl` | Human similarity judgements for document pairs |
| `classification.jsonl` | Expected categories |
| `rag_questions.jsonl` | Grounded RAG questions with reference answers |
| `citations.jsonl` | Claim-level citation ground truth (incl. unsupported claims) |
| `abstention.jsonl` | Answerable vs. unanswerable questions |
| `duplicate_corpus.jsonl` / `duplicates.jsonl` | Exact / near / none duplicate pairs |

Metrics computed by the framework:

* retrieval — Precision@K, Recall@K, F1@K, MRR, NDCG@K, Hit Rate@K
* similarity — Spearman, Pearson, NDCG@K, Precision@K
* classification — accuracy, macro precision/recall/F1, per-class scores, confusion matrix
* clustering — ARI, NMI, Silhouette, Davies-Bouldin, noise ratio
* duplicates — pair precision/recall/F1, relation accuracy, exact-match recall
* RAG — faithfulness, answer relevancy, context precision/recall, citation accuracy, hallucination rate
* citations — citation precision/recall, claim support rate, unsupported-claim rate, dangling markers
* abstention — abstention accuracy, false-abstention rate, false-answer rate
* system — p50/p95/p99 latency, throughput, error/timeout rate, peak memory, indexing docs/min

### Running a benchmark

```bash
# baseline
.venv/bin/python scripts/bench.py run --label baseline

# a candidate change (one variable at a time)
.venv/bin/python scripts/bench.py run --label chunk400 --chunk-size 400 --chunk-overlap 60

# compare candidate against baseline (markdown table with deltas)
.venv/bin/python scripts/bench.py compare baseline chunk400

# sweep one parameter
.venv/bin/python scripts/bench.py sweep --parameter chunk_size --values 400,800,1200
.venv/bin/python scripts/bench.py sweep --parameter duplicate_threshold --values 0.8,0.85,0.92
.venv/bin/python scripts/bench.py sweep --parameter reranker --values none,lexical,embedding
.venv/bin/python scripts/bench.py sweep --parameter abstention_min_overlap --values 0,0.1,0.2,0.3

# quality gates and history
.venv/bin/python scripts/bench.py gate baseline
.venv/bin/python scripts/bench.py history
.venv/bin/python scripts/bench.py runs
```

Every saved run records the model, embedding provider, chunking, retrieval
weights, reranker, seed, dataset version and platform in its `config` block, so
two runs are always comparable.

Quality gates live in `backend/evaluation/thresholds.json`. They define the
minimum acceptable metric values; they are *not* recorded results.

---

## 5. Load testing

```bash
.venv/bin/python scripts/run_load_test.py --users 25 --spawn-rate 5 --duration 60s
```

The runner starts an isolated API server, seeds a corpus, executes the Locust
scenario in `tests/perf/locustfile.py` and writes
`results/load_test_report.json` with per-endpoint p50/p95/p99, requests/sec,
error rate and the CPU/memory profile of the server process.

Locust can also be used interactively:

```bash
.venv/bin/locust -f tests/perf/locustfile.py --host http://127.0.0.1:8000
```

---

## 6. Dashboard

```bash
.venv/bin/python scripts/build_dashboard.py
```

Produces `results/dashboard.html` (self-contained, no external assets) and
`results/dashboard.json` with: current benchmark results, retrieval quality per
strategy, NLP metrics, RAG quality, MCP tool reliability, API latency,
historical run comparison, detected regressions and failed test cases.

The same data is served by the API at `GET /api/v1/evaluate/dashboard`.

---

## 7. MCP server

```bash
.venv/bin/python -m mcp_server.server        # stdio transport
```

Tools exposed: `search_documents`, `find_similar_documents`, `cluster_documents`,
`classify_document`, `detect_duplicates`, `ask_knowledge_base`,
`get_document_metadata`, `ingest_document`, `list_documents`.

---

## 8. Adding tests

* Put pure logic in `tests/unit/`, infrastructure behaviour in
  `tests/integration/`, workflow assertions in `tests/e2e/`.
* Mark every test file (`pytestmark = pytest.mark.integration`).
* Never assert on hardcoded benchmark scores — run the benchmark and assert on
  the *relationship* between configurations, or on the quality gates.
* Keep test data inside `tests/` or `backend/evaluation/datasets/`; never point
  a test at the configured production database.
