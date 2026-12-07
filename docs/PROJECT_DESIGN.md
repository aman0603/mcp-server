# Enterprise Knowledge Server — Project Design & Architecture

## 1. Overview

The **MCP-Based Enterprise Knowledge Server** (`enterprise-knowledge-server`) is a standalone semantic knowledge retrieval and document intelligence platform. It enables AI assistants (Claude Desktop, Claude Code, and other MCP-compatible clients) and web clients to ingest, index, search, compare, cluster, classify, and query enterprise documents with grounded citations.

### Core Objectives
1. **Semantic & Hybrid Retrieval**: Combine dense vector search (Qdrant + Sentence Transformers) with sparse lexical search (BM25) using Reciprocal Rank Fusion (RRF) so queries succeed whether or not exact keywords match.
2. **Multi-Format Document Processing**: Ingest PDF, DOCX, TXT, and CSV files, extract clean text and structural metadata, and split them into overlapping, context-preserving chunks.
3. **Document Intelligence (NLP)**:
   - **Similarity Search**: Find semantically related documents via document-level centroid embeddings.
   - **Duplicate & Near-Duplicate Detection**: Identify exact (SHA-256 content hash) and near-duplicate (cosine similarity above configurable threshold) documents.
   - **Automatic Clustering**: Group related documents using HDBSCAN (with graceful fallback to Agglomerative/KMeans for very small corpora) and generate cluster keywords via TF-IDF.
   - **Zero-Shot / Centroid Classification**: Categorize documents into enterprise domains (e.g., Policy, Technical, Financial, Legal, HR, Research, Operations) using embedding similarity against category prototypes or trained scikit-learn classifiers.
4. **Grounded RAG Question Answering**: Retrieve top-k evidence chunks, construct a structured prompt, generate an answer (supporting OpenAI-compatible LLMs, Ollama, or an extractive fallback when no LLM key is configured), and attach verifiable source citations.
5. **MCP-First Integration**: Expose all capabilities as standardized Model Context Protocol (MCP) tools and resources, backed by the same modular core services as the FastAPI REST API.

---

## 2. System Architecture

```
+-------------------------------------------------------------------+
|                        Clients & Consumers                        |
|   Claude Desktop / Claude Code (MCP)    |   React/TS Frontend     |
+--------------------+--------------------+------------+------------+
                     | (stdio / SSE)                   | (HTTP/REST)
                     v                                 v
+-----------------------------------------+   +---------------------+
|           mcp_server/                   |   |   backend/api/      |
|  Tools: search_documents,               |   |   FastAPI Routers   |
|  find_similar_documents,                |   |   /documents,       |
|  cluster_documents, classify_document,  |   |   /search, /rag,    |
|  detect_duplicates, ask_knowledge_base, |   |   /nlp, /evaluate   |
|  get_document_metadata                  |   +----------+----------+
+--------------------+--------------------+              |
                     |                                   |
                     +-----------------+-----------------+
                                       |
                                       v
+-------------------------------------------------------------------+
|                     Backend Core Services                         |
|                                                                   |
|  ingestion/   --> extraction/ --> chunking/ --> embeddings/       |
|                                                      |            |
|  retrieval/ (Hybrid: Qdrant Vector + BM25 + RRF) <---+            |
|  nlp/       (Similarity, Duplicate Detection, RAG, Citations)     |
|  clustering/ (HDBSCAN + TF-IDF topic labels)                      |
|  classification/ (Zero-shot embedding & sklearn classifier)       |
|  evaluation/ (Precision@K, Recall@K, MRR, Citation Grounding)     |
+---------------------------------+---------------------------------+
                                  |
          +-----------------------+-----------------------+
          v                       v                       v
+-------------------+   +-------------------+   +-------------------+
|      Qdrant       |   |    PostgreSQL     |   |   Redis + Celery  |
| (Vector & Payload |   | (Metadata, Chunks |   |  (Async Ingestion |
|     Storage)      |   |  & Job Tracking)  |   |    & Indexing)    |
+-------------------+   +-------------------+   +-------------------+
```

---

## 3. Repository Layout

```
enterprise-knowledge-server/
├── backend/
│   ├── __init__.py
│   ├── config.py                 # Pydantic settings (.env driven)
│   ├── db/                       # SQLAlchemy models & session management
│   ├── api/                      # FastAPI app, schemas, and route modules
│   ├── ingestion/                # File validation, hashing, ingestion pipeline, Celery tasks
│   ├── extraction/               # PDF, DOCX, TXT, CSV extractors
│   ├── chunking/                 # Recursive/sentence-aware text chunker
│   ├── embeddings/               # SentenceTransformer & pluggable embedding providers
│   ├── retrieval/                # Qdrant store, BM25 index, hybrid RRF retriever
│   ├── nlp/                      # Similarity, duplicate detection, RAG & citations
│   ├── clustering/               # HDBSCAN document clustering & keyword labeling
│   ├── classification/           # Zero-shot & supervised document classification
│   └── evaluation/               # Retrieval & RAG citation evaluation metrics
├── mcp_server/                   # (Phase 2) Official Python MCP SDK server
│   ├── tools/
│   ├── resources/
│   └── server.py
├── frontend/                     # (Phase 3) React + TypeScript UI
├── tests/                        # Unit & integration tests
├── docs/
│   └── PROJECT_DESIGN.md         # This document
├── docker-compose.yml
├── .env.example
├── pyproject.toml
└── README.md
```

---

## 4. Data Model & Storage Strategy

### Relational Database (PostgreSQL / SQLite in local dev)
- **`documents`**: `id` (UUID), `filename`, `file_type`, `content_hash` (SHA-256), `title`, `author`, `category`, `source`, `created_at`, `updated_at`, `char_count`, `chunk_count`, `status` (`pending`, `indexed`, `failed`), `metadata_json`.
- **`chunks`**: `id` (UUID), `document_id` (FK), `chunk_index`, `text`, `token_count`, `start_char`, `end_char`, `metadata_json`.

### Vector Database (Qdrant)
- Collection: `enterprise_chunks` (cosine distance).
- Point ID: chunk UUID.
- Payload: `document_id`, `chunk_index`, `filename`, `author`, `category`, `source`, `created_at`, `text`.
- Document-level embeddings: computed as the L2-normalized mean of a document's chunk embeddings (stored/cached for fast similarity, clustering, and duplicate detection).

---

## 5. Build Phases

1. **Phase 1 — Complete Backend (`backend/` + `tests/`)**:
   - Configuration, database layer, extractors, chunker, embeddings, Qdrant + BM25 hybrid retrieval, NLP (similarity, duplicates, RAG), clustering, classification, evaluation, FastAPI endpoints, Celery worker task, and comprehensive automated tests.
2. **Phase 2 — MCP Server (`mcp_server/`)**:
   - Implement MCP tools & resources using the official Python `mcp` SDK wired directly to the backend services.
3. **Phase 3 — Frontend & Deployment (`frontend/`, `docker-compose.yml`)**:
   - React + TypeScript dashboard for document upload, semantic search, cluster visualization, and RAG Q&A, plus full Docker Compose orchestration.
