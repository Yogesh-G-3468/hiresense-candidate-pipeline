"""Hybrid search with pgvector HNSW + tsvector RRF (PostgreSQL) and FTS5 + cosine RRF (SQLite)."""

from hiresense.search.embeddings import EmbeddingProvider, build_embedding_provider
from hiresense.search.index import HybridSearchIndex, SearchHit

__all__ = [
    "EmbeddingProvider",
    "HybridSearchIndex",
    "SearchHit",
    "build_embedding_provider",
]
