"""Application configuration using Pydantic Settings."""

from functools import lru_cache
from pathlib import Path

from pydantic import field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

LLM_PROVIDERS = ("none", "openai", "google", "openrouter")


class Settings(BaseSettings):
    """Central configuration loaded from environment variables and .env."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    app_name: str = "Enterprise Knowledge Server"
    app_env: str = "development"
    debug: bool = True
    data_dir: Path = Path("./data")

    # Relational Database
    database_url: str = "sqlite:///./data/knowledge.db"

    # Qdrant
    qdrant_location: str | None = "./data/qdrant"
    qdrant_url: str | None = None
    qdrant_api_key: str | None = None
    qdrant_collection: str = "enterprise_chunks"

    # Embeddings
    embedding_provider: str = "sentence-transformers"
    embedding_model: str = "all-MiniLM-L6-v2"
    embedding_dimension: int = 384

    # Chunking
    chunk_size: int = 800
    chunk_overlap: int = 120

    # Retrieval & NLP
    hybrid_vector_weight: float = 0.65
    hybrid_bm25_weight: float = 0.35
    duplicate_similarity_threshold: float = 0.92
    min_cluster_size: int = 2

    # LLM for RAG
    llm_provider: str = "none"  # "none" | "openai" | "google" | "openrouter"
    llm_model: str | None = None  # overrides the selected provider's default model
    openai_api_key: str | None = None
    openai_base_url: str = "https://api.openai.com/v1"
    openai_model: str = "gpt-4o-mini"
    google_api_key: str | None = None  # Google AI Studio key, used via Gemini's OpenAI-compatible endpoint
    google_base_url: str = "https://generativelanguage.googleapis.com/v1beta/openai"
    google_model: str = "gemini-2.5-flash"
    openrouter_api_key: str | None = None
    openrouter_base_url: str = "https://openrouter.ai/api/v1"
    openrouter_model: str = "openai/gpt-4o-mini"  # OpenRouter ids are "<org>/<model>"
    rag_abstention_min_overlap: float = 0.0

    # Celery / Redis
    celery_broker_url: str = "redis://localhost:6379/0"
    celery_result_backend: str = "redis://localhost:6379/1"
    use_async_ingestion: bool = False

    # Security & tenancy
    auth_enabled: bool = False
    api_keys: dict[str, str] = {}
    default_tenant_id: str = "default"
    max_upload_bytes: int = 25 * 1024 * 1024
    cors_origins: list[str] = ["*"]

    # Evaluation defaults
    eval_top_k: int = 5
    eval_seed: int = 20240101

    @field_validator("llm_provider")
    @classmethod
    def _known_llm_provider(cls, v: str) -> str:
        if v not in LLM_PROVIDERS:
            raise ValueError(f"llm_provider must be one of {LLM_PROVIDERS}, got {v!r}")
        return v

    def llm_endpoint(self) -> tuple[str, str, str] | None:
        """(base_url, api_key, model) of the selected LLM provider, or None if RAG stays extractive."""
        if self.llm_provider == "none":
            return None
        base_url, key, model = {
            "openai": (self.openai_base_url, self.openai_api_key, self.openai_model),
            "google": (self.google_base_url, self.google_api_key, self.google_model),
            "openrouter": (self.openrouter_base_url, self.openrouter_api_key, self.openrouter_model),
        }[self.llm_provider]
        return (base_url.rstrip("/"), key, self.llm_model or model) if key else None


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return cached application settings."""
    settings = Settings()
    settings.data_dir.mkdir(parents=True, exist_ok=True)
    return settings
