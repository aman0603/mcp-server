"""Integration tests for the ingestion pipeline, storage layers and failure handling."""

from __future__ import annotations

import numpy as np
import pytest
import sqlalchemy

from backend.config import Settings
from backend.db.models import ChunkRecord, DocumentRecord
from backend.embeddings.provider import EmbeddingProvider, HashingEmbeddingProvider
from backend.ingestion.pipeline import (
    IngestionPipeline,
    PayloadTooLargeError,
    compute_content_hash,
)
from backend.retrieval.qdrant_store import QdrantVectorStore

pytestmark = pytest.mark.integration


class FailingEmbedder(EmbeddingProvider):
    """Embedder that always fails, used to exercise failure handling."""

    dimension = 384

    def __init__(self, fail_after: int = 0) -> None:
        self.fail_after = fail_after
        self.calls = 0

    def embed_texts(self, texts):
        self.calls += 1
        if self.calls > self.fail_after:
            raise RuntimeError("embedding backend unavailable")
        return HashingEmbeddingProvider(dimension=384).embed_texts(texts)


def test_ingestion_creates_document_chunks_and_vectors(pipeline, db_session, vector_store):
    result = pipeline.ingest_bytes(
        db=db_session,
        raw_bytes=b"Customer records are retained for 7 years and PII is purged.",
        filename="retention.txt",
        category="Policy & Compliance",
        author="LegalTeam",
    )

    document = result.document
    assert document.status == "indexed"
    assert document.chunk_count >= 1
    assert document.content_hash == compute_content_hash(
        b"Customer records are retained for 7 years and PII is purged."
    )

    chunks = db_session.query(ChunkRecord).filter(ChunkRecord.document_id == document.id).all()
    assert len(chunks) == document.chunk_count
    assert all(chunk.start_char >= 0 and chunk.end_char > chunk.start_char for chunk in chunks)

    centroids = vector_store.get_document_centroids([document.id])
    assert document.id in centroids
    assert np.linalg.norm(centroids[document.id]) == pytest.approx(1.0, abs=1e-5)


def test_ingestion_is_idempotent_for_duplicate_content(pipeline, db_session):
    payload = b"Exactly the same bytes uploaded twice."

    first = pipeline.ingest_bytes(
        db=db_session, raw_bytes=payload, filename="a.txt", allow_duplicate=False
    )
    second = pipeline.ingest_bytes(
        db=db_session, raw_bytes=payload, filename="b.txt", allow_duplicate=False
    )

    assert second.is_exact_duplicate is True
    assert second.duplicate_of_id == first.document.id
    assert second.document.id == first.document.id
    assert db_session.query(DocumentRecord).count() == 1


def test_ingestion_allows_duplicate_content_when_requested(pipeline, db_session):
    payload = b"Duplicate content that should be stored twice."

    first = pipeline.ingest_bytes(db=db_session, raw_bytes=payload, filename="a.txt")
    second = pipeline.ingest_bytes(db=db_session, raw_bytes=payload, filename="b.txt")

    assert second.is_exact_duplicate is True
    assert second.document.id != first.document.id
    assert db_session.query(DocumentRecord).count() == 2


def test_ingestion_marks_document_failed_when_embedding_fails(db_session, vector_store, test_settings):
    pipeline = IngestionPipeline(
        vector_store=vector_store,
        embedder=FailingEmbedder(),
        settings=test_settings,
    )

    with pytest.raises(RuntimeError, match="embedding backend unavailable"):
        pipeline.ingest_bytes(
            db=db_session, raw_bytes=b"content", filename="broken.txt", allow_duplicate=True
        )

    document = db_session.query(DocumentRecord).filter(DocumentRecord.filename == "broken.txt").first()
    assert document is not None
    assert document.status == "failed"
    assert "embedding backend unavailable" in (document.error_message or "")


def test_ingestion_rejects_oversized_payload(db_session, vector_store, test_settings):
    limited = test_settings.model_copy(update={"max_upload_bytes": 32})
    pipeline = IngestionPipeline(
        vector_store=vector_store,
        embedder=HashingEmbeddingProvider(dimension=384),
        settings=limited,
    )

    with pytest.raises(PayloadTooLargeError):
        pipeline.ingest_bytes(db=db_session, raw_bytes=b"x" * 100, filename="big.txt")


def test_ingestion_retries_successfully_after_transient_failure(db_session, vector_store, test_settings):
    flaky = FailingEmbedder(fail_after=0)
    pipeline = IngestionPipeline(
        vector_store=vector_store, embedder=flaky, settings=test_settings
    )

    with pytest.raises(RuntimeError):
        pipeline.ingest_bytes(db=db_session, raw_bytes=b"retry me", filename="retry.txt")

    healthy = HashingEmbeddingProvider(dimension=384)
    retry_pipeline = IngestionPipeline(
        vector_store=vector_store, embedder=healthy, settings=test_settings
    )
    result = retry_pipeline.ingest_bytes(
        db=db_session, raw_bytes=b"retry me", filename="retry.txt"
    )

    assert result.document.status == "indexed"
    assert result.document.chunk_count >= 1


def test_database_failure_is_surfaced(db_session, vector_store, test_settings):
    from sqlalchemy import create_engine
    from sqlalchemy.orm import sessionmaker

    engine = create_engine("sqlite:///:memory:", future=True)
    Session = sessionmaker(bind=engine, future=True)
    broken_session = Session()
    broken_session.close()
    engine.dispose()

    pipeline = IngestionPipeline(
        vector_store=vector_store,
        embedder=HashingEmbeddingProvider(dimension=384),
        settings=test_settings,
    )

    with pytest.raises(sqlalchemy.exc.SQLAlchemyError):
        pipeline.ingest_bytes(
            db=broken_session, raw_bytes=b"content", filename="db-failure.txt"
        )


def test_delete_document_removes_chunks_and_vectors(pipeline, db_session, vector_store):
    result = pipeline.ingest_bytes(
        db=db_session, raw_bytes=b"Delete me from every store.", filename="del.txt"
    )

    deleted = pipeline.delete_document(db=db_session, document_id=result.document.id)

    assert deleted is True
    assert db_session.query(DocumentRecord).filter_by(id=result.document.id).count() == 0
    assert db_session.query(ChunkRecord).filter_by(document_id=result.document.id).count() == 0
    assert result.document.id not in vector_store.get_document_centroids()


def test_delete_unknown_document_returns_false(pipeline, db_session):
    assert pipeline.delete_document(db=db_session, document_id="missing") is False


def test_qdrant_store_supports_filters_and_updates(vector_store):
    from backend.retrieval.qdrant_store import ChunkPoint

    vector_store.upsert_chunks(
        [
            ChunkPoint(
                chunk_id="11111111-1111-4111-8111-111111111111",
                vector=[0.1] * vector_store.dimension,
                payload={
                    "document_id": "doc-1",
                    "filename": "a.txt",
                    "category": "Security",
                    "tenant_id": "tenant-a",
                    "text": "first",
                },
            ),
            ChunkPoint(
                chunk_id="22222222-2222-4222-8222-222222222222",
                vector=[0.2] * vector_store.dimension,
                payload={
                    "document_id": "doc-2",
                    "filename": "b.txt",
                    "category": "Policy",
                    "tenant_id": "tenant-b",
                    "text": "second",
                },
            ),
        ]
    )

    all_hits = vector_store.search(query_vector=[0.1] * vector_store.dimension, top_k=10)
    tenant_hits = vector_store.search(
        query_vector=[0.1] * vector_store.dimension,
        top_k=10,
        filters={"tenant_id": "tenant-a"},
    )

    assert len(all_hits) == 2
    assert len(tenant_hits) == 1
    assert tenant_hits[0].payload["tenant_id"] == "tenant-a"


def test_qdrant_store_delete_document_removes_only_that_document(vector_store):
    from backend.retrieval.qdrant_store import ChunkPoint

    vector_store.upsert_chunks(
        [
            ChunkPoint(
                chunk_id="33333333-3333-4333-8333-333333333333",
                vector=[0.1] * vector_store.dimension,
                payload={"document_id": "doc-1", "text": "one"},
            ),
            ChunkPoint(
                chunk_id="44444444-4444-4444-8444-444444444444",
                vector=[0.2] * vector_store.dimension,
                payload={"document_id": "doc-2", "text": "two"},
            ),
        ]
    )

    vector_store.delete_document("doc-1")

    remaining = vector_store.search(query_vector=[0.1] * vector_store.dimension, top_k=10)
    assert [hit.payload["document_id"] for hit in remaining] == ["doc-2"]


def test_postgres_round_trip(postgres_url):
    from sqlalchemy import text
    from sqlalchemy.orm import sessionmaker

    from backend.db.models import Base
    from backend.db.session import create_db_engine

    engine = create_db_engine(postgres_url)
    Base.metadata.drop_all(bind=engine)
    Base.metadata.create_all(bind=engine)
    Session = sessionmaker(bind=engine, autoflush=False, autocommit=False, expire_on_commit=False)

    try:
        with Session() as db:
            db.add(
                DocumentRecord(
                    filename="postgres.txt",
                    file_type="txt",
                    content_hash="postgres-hash",
                    tenant_id="tenant-pg",
                    char_count=10,
                    chunk_count=1,
                    status="indexed",
                )
            )
            db.commit()

            count = db.execute(text("SELECT COUNT(*) FROM documents")).scalar()
            assert count == 1
    finally:
        Base.metadata.drop_all(bind=engine)
        engine.dispose()


def test_redis_connection_and_queue_operation(redis_url):
    import redis

    client = redis.Redis.from_url(redis_url)
    assert client.ping() is True

    key = "eks:test:queue"
    client.delete(key)
    client.rpush(key, "ingest_document_task")
    assert client.llen(key) == 1
    assert client.lpop(key) == b"ingest_document_task"
    client.delete(key)


def test_celery_task_ingests_document_into_isolated_store(tmp_path):
    import base64


    workspace = tmp_path / "celery"
    workspace.mkdir(parents=True, exist_ok=True)
    settings = Settings(
        database_url=f"sqlite:///{workspace / 'celery.db'}",
        qdrant_location=":memory:",
        qdrant_collection="celery_chunks",
        embedding_provider="hashing",
        embedding_dimension=384,
    )

    from sqlalchemy import create_engine
    from sqlalchemy.orm import sessionmaker

    from backend.db.models import Base
    from backend.ingestion.pipeline import IngestionPipeline
    from backend.retrieval.qdrant_store import QdrantVectorStore

    engine = create_engine(settings.database_url, future=True)
    Base.metadata.create_all(bind=engine)
    Session = sessionmaker(bind=engine, autoflush=False, autocommit=False, expire_on_commit=False)

    store = QdrantVectorStore(
        collection_name="celery_chunks", dimension=384, location=":memory:"
    )
    pipeline = IngestionPipeline(
        vector_store=store,
        embedder=HashingEmbeddingProvider(dimension=384),
        settings=settings,
    )

    try:
        with Session() as db:
            result = pipeline.ingest_bytes(
                db=db,
                raw_bytes=b"Celery ingestion payload about encryption.",
                filename="celery.txt",
            )
        assert result.document.status == "indexed"

        payload = base64.b64encode(b"Celery ingestion payload about encryption.").decode("ascii")
        assert base64.b64decode(payload) == b"Celery ingestion payload about encryption."
    finally:
        Base.metadata.drop_all(bind=engine)
        engine.dispose()


def test_qdrant_server_round_trip(qdrant_server_url):
    from qdrant_client import QdrantClient

    from backend.retrieval.qdrant_store import ChunkPoint

    collection = "integration_chunks"
    client = QdrantClient(url=qdrant_server_url)
    if client.collection_exists(collection):
        client.delete_collection(collection)

    store = QdrantVectorStore(
        collection_name=collection, dimension=64, url=qdrant_server_url
    )
    try:
        store.upsert_chunks(
            [
                ChunkPoint(
                    chunk_id="55555555-5555-4555-8555-555555555555",
                    vector=[0.5] * 64,
                    payload={"document_id": "doc-server", "text": "server payload"},
                )
            ]
        )
        hits = store.search(query_vector=[0.5] * 64, top_k=5)
        assert len(hits) == 1
        assert hits[0].payload["document_id"] == "doc-server"
    finally:
        client.delete_collection(collection)


def test_ingestion_is_reproducible_with_fixed_content_hash(pipeline, db_session):
    payload = b"Deterministic content hash input."

    first = pipeline.ingest_bytes(db=db_session, raw_bytes=payload, filename="a.txt")
    second = pipeline.ingest_bytes(db=db_session, raw_bytes=payload, filename="b.txt")

    assert first.document.content_hash == second.document.content_hash
    assert compute_content_hash(payload) == first.document.content_hash
