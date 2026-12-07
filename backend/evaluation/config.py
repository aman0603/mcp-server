"""Benchmark configuration describing exactly how a measurement was produced."""

from __future__ import annotations

import platform
import sys
from dataclasses import asdict, dataclass, field
from typing import Any

from backend.config import Settings


@dataclass
class BenchmarkConfig:
    """Fully explicit configuration for a reproducible benchmark run."""

    label: str = "baseline"
    embedding_provider: str = "hashing"
    embedding_model: str = "hashing-384"
    embedding_dimension: int = 384
    chunk_size: int = 800
    chunk_overlap: int = 120
    retrieval_mode: str = "hybrid"
    vector_weight: float = 0.65
    bm25_weight: float = 0.35
    rrf_k: int = 60
    reranker: str = "none"
    top_k: int = 5
    duplicate_threshold: float = 0.92
    abstention_min_overlap: float = 0.0
    min_cluster_size: int = 2
    seed: int = 20240101
    llm_provider: str = "none"
    openai_model: str | None = None
    datasets_dir: str | None = None  # overrides datasets/ per file; missing files fall back to the default
    notes: str = ""
    extra: dict[str, Any] = field(default_factory=dict)

    def to_settings(self) -> Settings:
        """Build the application settings used for this benchmark."""
        return Settings(
            app_env="eval",
            database_url="sqlite:///:memory:",
            qdrant_location=":memory:",
            qdrant_collection="eval_chunks",
            embedding_provider=self.embedding_provider,
            embedding_model=self.embedding_model,
            embedding_dimension=self.embedding_dimension,
            chunk_size=self.chunk_size,
            chunk_overlap=self.chunk_overlap,
            hybrid_vector_weight=self.vector_weight,
            hybrid_bm25_weight=self.bm25_weight,
            duplicate_similarity_threshold=self.duplicate_threshold,
            min_cluster_size=self.min_cluster_size,
            llm_provider=self.llm_provider,
            openai_model=self.openai_model or "gpt-4o-mini",
            rag_abstention_min_overlap=self.abstention_min_overlap,
            auth_enabled=False,
        )

    def to_metadata(self) -> dict[str, Any]:
        """Serialisable description of the benchmark configuration."""
        data = asdict(self)
        data["python_version"] = sys.version.split()[0]
        data["platform"] = platform.platform()
        data["dataset_version"] = dataset_manifest_version()
        return data


def dataset_manifest_version() -> str:
    """Return the version of the bundled evaluation datasets."""
    from backend.evaluation.datasets_manifest import manifest_version

    return manifest_version()
