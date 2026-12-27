"""Embedding providers: OpenAI-compatible API, FastEmbed ONNX neural, or zero-download local LSA/hashed."""

from __future__ import annotations

import hashlib
import logging
import re
from abc import ABC, abstractmethod

import numpy as np

from hiresense.config import Settings

logger = logging.getLogger("hiresense.embeddings")
_TOKEN_RE = re.compile(r"[a-z0-9+#.]{2,}")

# Lightweight domain synonym map so even the zero-download offline embedder captures key equivalences
_SYNONYMS: dict[str, list[str]] = {
    "bengaluru": ["bangalore", "blr"],
    "bangalore": ["bengaluru", "blr"],
    "mumbai": ["bombay"],
    "gurugram": ["gurgaon"],
    "java": ["jvm", "spring"],
    "jvm": ["java", "kotlin"],
    "backend": ["server", "api", "microservices"],
    "frontend": ["ui", "react", "typescript"],
    "ml": ["machine", "learning", "pytorch", "ai"],
    "ai": ["ml", "llm", "rag", "transformers"],
    "k8s": ["kubernetes", "containers", "docker"],
    "kubernetes": ["k8s", "docker", "containers"],
    "sre": ["platform", "devops", "infrastructure"],
    "fintech": ["payments", "banking", "razorpay", "phonepe", "stripe", "paytm"],
    "payments": ["fintech", "billing", "stripe", "razorpay", "phonepe"],
    "senior": ["sr", "sde3", "experienced"],
    "lead": ["staff", "principal", "architect"],
    "data": ["etl", "pipeline", "spark", "airflow", "dbt", "snowflake"],
}


def _l2_normalize(mat: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(mat, axis=1, keepdims=True)
    norms = np.where(norms == 0.0, 1.0, norms)
    return (mat / norms).astype(np.float32)


class EmbeddingProvider(ABC):
    name: str
    dim: int

    @abstractmethod
    def embed(self, texts: list[str]) -> np.ndarray:
        """Return L2-normalized float32 matrix of shape (len(texts), dim)."""


class LocalHashedSemanticEmbedder(EmbeddingProvider):
    """Fast, deterministic, zero-download dense 384-dim embedder (word + char n-grams + synonyms)."""

    name = "local_hashed_semantic_384"

    def __init__(self, dim: int = 384) -> None:
        self.dim = dim

    def _encode_one(self, text: str) -> np.ndarray:
        vec = np.zeros(self.dim, dtype=np.float32)
        low = text.lower()
        tokens = _TOKEN_RE.findall(low)
        expanded: list[tuple[str, float]] = []
        for t in tokens:
            expanded.append((f"w:{t}", 1.0))
            for syn in _SYNONYMS.get(t, []):
                expanded.append((f"w:{syn}", 0.55))
            # Character 3-grams for typo & morphology robustness
            if len(t) >= 4:
                for i in range(len(t) - 2):
                    expanded.append((f"c:{t[i:i+3]}", 0.25))
        # Bigrams for phrases like "spring boot" / "senior java"
        for i in range(len(tokens) - 1):
            expanded.append((f"b:{tokens[i]}_{tokens[i+1]}", 0.7))

        for feat, weight in expanded:
            digest = hashlib.blake2b(feat.encode("utf-8"), digest_size=8).digest()
            h1 = int.from_bytes(digest[:4], "little")
            h2 = int.from_bytes(digest[4:], "little")
            idx = h1 % self.dim
            sign = 1.0 if (h2 & 1) == 0 else -1.0
            vec[idx] += sign * weight
        return vec

    def embed(self, texts: list[str]) -> np.ndarray:
        if not texts:
            return np.zeros((0, self.dim), dtype=np.float32)
        mat = np.vstack([self._encode_one(t) for t in texts])
        return _l2_normalize(mat)


class FastEmbedProvider(EmbeddingProvider):
    """Neural ONNX embeddings (BAAI/bge-small-en-v1.5, 384-dim) via fastembed."""

    def __init__(self, model_name: str = "BAAI/bge-small-en-v1.5") -> None:
        from fastembed import TextEmbedding

        self.name = f"fastembed:{model_name}"
        self._model = TextEmbedding(model_name=model_name)
        self.dim = 384

    def embed(self, texts: list[str]) -> np.ndarray:
        if not texts:
            return np.zeros((0, self.dim), dtype=np.float32)
        vecs = list(self._model.embed(texts, batch_size=64))
        mat = np.asarray(vecs, dtype=np.float32)
        self.dim = int(mat.shape[1])
        return _l2_normalize(mat)


class OpenAICompatEmbedder(EmbeddingProvider):
    """Remote OpenAI-compatible embeddings endpoint (OpenAI, Ollama, vLLM, etc.)."""

    def __init__(self, base_url: str, api_key: str, model: str, dim: int = 384) -> None:
        from openai import OpenAI

        self.name = f"openai:{model}"
        self.model = model
        self.dim = dim
        self._client = OpenAI(base_url=base_url, api_key=api_key or "ollama")

    def embed(self, texts: list[str]) -> np.ndarray:
        if not texts:
            return np.zeros((0, self.dim), dtype=np.float32)
        out: list[list[float]] = []
        for i in range(0, len(texts), 64):
            batch = texts[i : i + 64]
            resp = self._client.embeddings.create(model=self.model, input=batch)
            for item in sorted(resp.data, key=lambda d: d.index):
                out.append(item.embedding)
        mat = np.asarray(out, dtype=np.float32)
        self.dim = int(mat.shape[1])
        return _l2_normalize(mat)


def build_embedding_provider(settings: Settings) -> EmbeddingProvider:
    """Instantiate configured embedding backend with safe offline fallback."""
    backend = settings.embedding_backend
    if backend == "openai" and settings.embedding_base_url:
        return OpenAICompatEmbedder(
            base_url=settings.embedding_base_url,
            api_key=settings.embedding_api_key or settings.llm_api_key,
            model=settings.embedding_model,
            dim=settings.embedding_dim,
        )
    if backend == "fastembed":
        return FastEmbedProvider()
    if backend == "local_svd":
        return LocalHashedSemanticEmbedder(dim=settings.embedding_dim)

    # auto: prefer explicit remote embedding endpoint, else fastembed if cached/available, else local hashed
    if settings.embedding_base_url:
        try:
            return OpenAICompatEmbedder(
                base_url=settings.embedding_base_url,
                api_key=settings.embedding_api_key or settings.llm_api_key,
                model=settings.embedding_model,
                dim=settings.embedding_dim,
            )
        except Exception as exc:
            logger.warning("Remote embedder failed, falling back: %s", exc)
    return LocalHashedSemanticEmbedder(dim=settings.embedding_dim)
