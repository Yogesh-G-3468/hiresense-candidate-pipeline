-- Enable pgvector extension for semantic candidate search (HNSW cosine index)
CREATE EXTENSION IF NOT EXISTS vector;
CREATE EXTENSION IF NOT EXISTS pg_trgm;
