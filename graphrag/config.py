"""Central configuration for the GraphRAG Knowledge Explorer.

All tunables live here so the package, the Streamlit app and the tests read
from one place. Every field can be overridden with an environment variable,
which is how the deployed app and the offline tests stay in sync.
"""
from __future__ import annotations

import os
from dataclasses import dataclass, asdict


def _env(name: str, default: str) -> str:
    val = os.getenv(name)
    return val if val not in (None, "") else default


def _env_int(name: str, default: int) -> int:
    try:
        return int(os.getenv(name, str(default)))
    except (TypeError, ValueError):
        return default


def _env_float(name: str, default: float) -> float:
    try:
        return float(os.getenv(name, str(default)))
    except (TypeError, ValueError):
        return default


@dataclass
class Settings:
    """Runtime settings for the whole pipeline."""

    # --- LLM provider -----------------------------------------------------
    # provider: "groq" (default) or "gemini". The code is provider-agnostic;
    # Groq is the recommended free option (fast, no credit card).
    provider: str = "groq"
    groq_model: str = "llama-3.3-70b-versatile"
    gemini_model: str = "gemini-1.5-flash"
    temperature: float = 0.1
    max_tokens: int = 1024

    # --- Embeddings -------------------------------------------------------
    # backend: "tfidf"  -> scikit-learn, lightweight, deploy-friendly (default)
    #          "sentence-transformers" -> best quality, downloads MiniLM (local)
    #          "hashing" -> pure-numpy fallback, no deps (used by offline tests)
    embeddings: str = "tfidf"
    st_model: str = "sentence-transformers/all-MiniLM-L6-v2"
    hashing_dim: int = 256

    # --- Chunking ---------------------------------------------------------
    chunk_size: int = 900          # characters per chunk
    chunk_overlap: int = 150

    # --- Retrieval --------------------------------------------------------
    seed_entities: int = 6         # entities seeded by vector + name match
    max_hops: int = 2              # graph traversal depth from the seeds
    max_context_chunks: int = 8    # source passages assembled into the prompt
    max_relations: int = 40        # relations included in the context

    # --- Communities ------------------------------------------------------
    detect_communities: bool = True
    summarize_communities: bool = False  # costs extra LLM calls; off by default

    # --- Paths ------------------------------------------------------------
    corpus_dir: str = "data/corpus"
    cache_path: str = "graph_cache/graph.json"

    @classmethod
    def from_env(cls) -> "Settings":
        """Build settings, letting GRAPHRAG_* env vars override the defaults."""
        return cls(
            provider=_env("GRAPHRAG_PROVIDER", cls.provider),
            groq_model=_env("GRAPHRAG_GROQ_MODEL", cls.groq_model),
            gemini_model=_env("GRAPHRAG_GEMINI_MODEL", cls.gemini_model),
            temperature=_env_float("GRAPHRAG_TEMPERATURE", cls.temperature),
            embeddings=_env("GRAPHRAG_EMBEDDINGS", cls.embeddings),
            st_model=_env("GRAPHRAG_ST_MODEL", cls.st_model),
            hashing_dim=_env_int("GRAPHRAG_HASHING_DIM", cls.hashing_dim),
            chunk_size=_env_int("GRAPHRAG_CHUNK_SIZE", cls.chunk_size),
            chunk_overlap=_env_int("GRAPHRAG_CHUNK_OVERLAP", cls.chunk_overlap),
            seed_entities=_env_int("GRAPHRAG_SEED_ENTITIES", cls.seed_entities),
            max_hops=_env_int("GRAPHRAG_MAX_HOPS", cls.max_hops),
            max_context_chunks=_env_int(
                "GRAPHRAG_MAX_CONTEXT_CHUNKS", cls.max_context_chunks
            ),
            corpus_dir=_env("GRAPHRAG_CORPUS_DIR", cls.corpus_dir),
            cache_path=_env("GRAPHRAG_CACHE_PATH", cls.cache_path),
        )

    def to_dict(self) -> dict:
        return asdict(self)
