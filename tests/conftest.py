"""Shared pytest fixtures for the full test and benchmark framework.

Every fixture is isolated: in-memory or temporary-directory databases, an
in-process Qdrant collection and deterministic embeddings. No test ever touches
production data or the configured application database.
"""

from __future__ import annotations

import os
import shutil
from collections.abc import Generator
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import create_engine
from sqlalchemy.orm import Session, sessionmaker
from sqlalchemy.pool import StaticPool

from backend.api import deps
from backend.api.main import create_app
from backend.classification.classifier import DocumentClassifier
from backend.config import Settings
from backend.db.models import Base
from backend.db.session import get_db
from backend.embeddings.provider import HashingEmbeddingProvider
from backend.ingestion.pipeline import IngestionPipeline
from backend.nlp.rag import KnowledgeRAG
from backend.retrieval.hybrid import HybridRetriever
from backend.retrieval.qdrant_store import QdrantVectorStore

TEST_DATA_DIR = Path(__file__).parent / "data"

# Deterministic corpus used by integration/e2e tests.
# (filename, category, author, source, text)
SAMPLE_DOCUMENTS: list[tuple[str, str, str, str, str]] = [
    (
        "gdpr_retention_policy.txt",
        "Policy & Compliance",
        "LegalTeam",
        "wiki",
        "The company data retention policy requires customer records to be stored for "
        "24 months. Customer PII must be encrypted at rest using AES-256 and in transit "
        "using TLS 1.3. Personal data access is reviewed quarterly by the compliance "
        "committee and deletion requests are fulfilled within 30 days.",
    ),
    (
        "encryption_standard.txt",
        "Security",
        "SecurityTeam",
        "wiki",
        "All customer data is encrypted with AES-256 at rest and TLS 1.3 in transit. "
        "Secrets are rotated every 90 days. Authentication uses OAuth2 with short lived "
        "tokens and every access to customer PII is logged for audit.",
    ),
    (
        "kubernetes_deployment.md",
        "Technical & Engineering",
        "PlatformTeam",
        "git",
        "# Kubernetes deployment guide\n\n"
        "Deploy FastAPI behind an ingress controller with Qdrant and Redis as separate "
        "stateful services. The ingestion worker runs as a Celery consumer. "
        "Use horizontal pod autoscaling and configure readiness probes on the health "
        "endpoint.",
    ),
    (
        "quarterly_financial_report.txt",
        "Financial",
        "FinanceTeam",
        "finance",
        "Quarterly revenue grew by 12 percent. Operating expenses for the quarter were "
        "4.2 million. The balance sheet remains healthy and the forecast for procurement "
        "spend was revised upwards by 6 percent.",
    ),
    (
        "employee_handbook.txt",
        "Human Resources",
        "PeopleTeam",
        "wiki",
        "The employee handbook covers onboarding, benefits, leave policy and performance "
        "review cycles. New joiners complete compliance training within the first week "
        "and meet their recruitment buddy during onboarding.",
    ),
    (
        "vendor_contract.txt",
        "Legal & Contracts",
        "LegalTeam",
        "contracts",
        "This vendor agreement includes an NDA, limitation of liability, indemnification "
        "and intellectual property ownership clauses. Terms of service termination "
        "requires 60 days notice.",
    ),
]


@pytest.fixture()
def test_settings() -> Settings:
    return Settings(
        app_env="test",
        database_url="sqlite:///:memory:",
        qdrant_location=":memory:",
        qdrant_collection="test_chunks",
        embedding_provider="hashing",
        embedding_dimension=384,
        chunk_size=300,
        chunk_overlap=50,
        llm_provider="none",
        auth_enabled=False,
    )


@pytest.fixture()
def db_session() -> Generator[Session, None, None]:
    engine = create_engine(
        "sqlite:///:memory:",
        connect_args={"check_same_thread": False},
        poolclass=StaticPool,
        future=True,
    )
    Base.metadata.create_all(bind=engine)
    TestingSession = sessionmaker(bind=engine, autoflush=False, autocommit=False, expire_on_commit=False)
    session = TestingSession()
    try:
        yield session
    finally:
        session.close()
        Base.metadata.drop_all(bind=engine)


@pytest.fixture()
def embedder() -> HashingEmbeddingProvider:
    return HashingEmbeddingProvider(dimension=384)


@pytest.fixture(scope="session")
def real_embedder():
    """Real sentence-transformers embedder used by end-to-end quality assertions."""
    pytest.importorskip("sentence_transformers")
    from backend.embeddings.provider import SentenceTransformerProvider

    return SentenceTransformerProvider(model_name="all-MiniLM-L6-v2", dimension=384)


@pytest.fixture()
def vector_store() -> QdrantVectorStore:
    return QdrantVectorStore(
        collection_name="test_chunks",
        dimension=384,
        location=":memory:",
    )


@pytest.fixture()
def pipeline(
    vector_store: QdrantVectorStore,
    embedder: HashingEmbeddingProvider,
    test_settings: Settings,
) -> IngestionPipeline:
    return IngestionPipeline(
        vector_store=vector_store,
        embedder=embedder,
        settings=test_settings,
    )


@pytest.fixture()
def retriever(
    vector_store: QdrantVectorStore,
    embedder: HashingEmbeddingProvider,
) -> HybridRetriever:
    return HybridRetriever(vector_store=vector_store, embedder=embedder)


@pytest.fixture()
def make_client(monkeypatch: pytest.MonkeyPatch):
    """Factory building an isolated TestClient around a given embedder/settings pair."""

    def _factory(embedder_instance, settings_instance, db_session, vector_store):
        app = create_app()

        def _override_get_db():
            yield db_session

        pipeline = IngestionPipeline(
            vector_store=vector_store, embedder=embedder_instance, settings=settings_instance
        )
        retriever = HybridRetriever(
            vector_store=vector_store,
            embedder=embedder_instance,
            vector_weight=settings_instance.hybrid_vector_weight,
            bm25_weight=settings_instance.hybrid_bm25_weight,
        )
        app.dependency_overrides[get_db] = _override_get_db
        monkeypatch.setattr(deps, "get_vector_store", lambda: vector_store)
        monkeypatch.setattr(deps, "get_embedder", lambda: embedder_instance)
        monkeypatch.setattr(deps, "get_ingestion_pipeline", lambda: pipeline)
        monkeypatch.setattr(deps, "get_retriever", lambda: retriever)
        monkeypatch.setattr(
            deps,
            "get_rag_engine",
            lambda: KnowledgeRAG(retriever=retriever, settings=settings_instance),
        )
        monkeypatch.setattr(
            deps, "get_classifier", lambda: DocumentClassifier(embedder=embedder_instance)
        )
        return app, pipeline, retriever

    return _factory


@pytest.fixture()
def client(
    db_session: Session,
    vector_store: QdrantVectorStore,
    embedder: HashingEmbeddingProvider,
    test_settings: Settings,
    make_client,
) -> Generator[TestClient, None, None]:
    app, _, _ = make_client(embedder, test_settings, db_session, vector_store)
    with TestClient(app) as c:
        yield c


@pytest.fixture()
def e2e_client(
    db_session: Session,
    vector_store: QdrantVectorStore,
    real_embedder,
    test_settings: Settings,
    make_client,
) -> Generator[TestClient, None, None]:
    """Client backed by real sentence-transformer embeddings for quality assertions."""
    settings = test_settings.model_copy(
        update={"embedding_provider": "sentence-transformers", "embedding_model": "all-MiniLM-L6-v2"}
    )
    app, _, _ = make_client(real_embedder, settings, db_session, vector_store)
    with TestClient(app) as c:
        yield c


@pytest.fixture()
def auth_settings() -> Settings:
    """Settings with API-key authentication and two isolated tenants enabled."""
    return Settings(
        app_env="test",
        database_url="sqlite:///:memory:",
        qdrant_location=":memory:",
        qdrant_collection="test_chunks",
        embedding_provider="hashing",
        embedding_dimension=384,
        chunk_size=300,
        chunk_overlap=50,
        llm_provider="none",
        auth_enabled=True,
        api_keys={"tenant-a-key": "tenant-a", "tenant-b-key": "tenant-b"},
        default_tenant_id="default",
    )


@pytest.fixture()
def auth_client(
    db_session: Session,
    vector_store: QdrantVectorStore,
    embedder: HashingEmbeddingProvider,
    pipeline: IngestionPipeline,
    retriever: HybridRetriever,
    auth_settings: Settings,
    monkeypatch: pytest.MonkeyPatch,
) -> Generator[TestClient, None, None]:
    """Client whose middleware enforces API keys and tenant scoping."""
    import backend.api.main as main_module

    app = create_app()

    def _override_get_db():
        yield db_session

    app.dependency_overrides[get_db] = _override_get_db
    monkeypatch.setattr(main_module, "get_settings", lambda: auth_settings)
    monkeypatch.setattr(deps, "get_vector_store", lambda: vector_store)
    monkeypatch.setattr(deps, "get_embedder", lambda: embedder)
    monkeypatch.setattr(deps, "get_ingestion_pipeline", lambda: pipeline)
    monkeypatch.setattr(deps, "get_retriever", lambda: retriever)
    monkeypatch.setattr(
        deps, "get_rag_engine", lambda: KnowledgeRAG(retriever=retriever, settings=auth_settings)
    )
    monkeypatch.setattr(
        deps, "get_classifier", lambda: DocumentClassifier(embedder=embedder)
    )

    with TestClient(app) as c:
        yield c


@pytest.fixture()
def seeded_corpus(
    pipeline: IngestionPipeline, db_session: Session
) -> dict[str, str]:
    """Ingest the deterministic sample corpus and map logical ids to uuids."""
    mapping: dict[str, str] = {}
    for filename, category, author, source, text in SAMPLE_DOCUMENTS:
        result = pipeline.ingest_bytes(
            db=db_session,
            raw_bytes=text.encode("utf-8"),
            filename=filename,
            category=category,
            author=author,
            source=source,
            allow_duplicate=False,
        )
        mapping[filename] = result.document.id
    return mapping


@pytest.fixture()
def temp_workspace(tmp_path: Path) -> Path:
    """Isolated filesystem workspace for tests that need persistent storage."""
    workspace = tmp_path / "workspace"
    workspace.mkdir(parents=True, exist_ok=True)
    return workspace


@pytest.fixture(scope="session")
def postgres_url() -> str:
    """PostgreSQL URL for real integration tests.

    Defaults to the disposable container from ``docker-compose.test.yml``.
    The test is skipped with an explicit reason when no server answers, never
    silently skipped.
    """
    url = os.environ.get("EKS_TEST_POSTGRES_URL", "postgresql+psycopg2://eks:eks@127.0.0.1:55432/eks_test")
    if not _service_reachable(url, "postgres"):
        pytest.skip(
            "PostgreSQL integration tests disabled: no server at "
            f"{url} (start docker-compose.test.yml or set EKS_TEST_POSTGRES_URL)"
        )
    return url


@pytest.fixture(scope="session")
def redis_url() -> str:
    """Redis URL for real integration tests (disposable container by default)."""
    url = os.environ.get("EKS_TEST_REDIS_URL", "redis://127.0.0.1:56379/0")
    if not _service_reachable(url, "redis"):
        pytest.skip(
            "Redis integration tests disabled: no server at "
            f"{url} (start docker-compose.test.yml or set EKS_TEST_REDIS_URL)"
        )
    return url


@pytest.fixture(scope="session")
def qdrant_server_url() -> str:
    """Qdrant server URL for real integration tests (disposable container by default)."""
    url = os.environ.get("EKS_TEST_QDRANT_URL", "http://127.0.0.1:56333")
    if not _service_reachable(url, "qdrant"):
        pytest.skip(
            "Qdrant server integration tests disabled: no server at "
            f"{url} (start docker-compose.test.yml or set EKS_TEST_QDRANT_URL)"
        )
    return url


def _service_reachable(url: str, kind: str) -> bool:
    """Return True when the configured service accepts connections."""
    try:
        if kind == "postgres":
            import psycopg2

            dsn = url.replace("postgresql+psycopg2://", "postgresql://")
            connection = psycopg2.connect(dsn, connect_timeout=3)
            connection.close()
            return True
        if kind == "redis":
            import redis

            client = redis.Redis.from_url(url, socket_connect_timeout=3)
            return bool(client.ping())
        if kind == "qdrant":
            from qdrant_client import QdrantClient

            client = QdrantClient(url=url, timeout=3)
            client.get_collections()
            return True
    except Exception:
        return False
    return False


@pytest.fixture()
def clean_data_dir() -> Generator[Path, None, None]:
    """Temporary DATA_DIR replacement that is removed after the test."""
    import tempfile

    tmp = Path(tempfile.mkdtemp(prefix="eks-data-"))
    try:
        yield tmp
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
