"""Environment-driven application configuration (zero hardcoded secrets)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Literal

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """All runtime configuration loaded from environment variables or `.env`."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
        case_sensitive=False,
    )

    # Storage
    database_url: str = Field(default="sqlite:///data/state/hiresense.db")
    object_store_backend: Literal["local", "s3"] = Field(default="local")
    object_store_local_dir: Path = Field(default=Path("data/object_store"))
    s3_bucket: str = Field(default="hiresense-raw")
    s3_endpoint_url: str | None = Field(default=None)
    s3_access_key_id: str | None = Field(default=None)
    s3_secret_access_key: str | None = Field(default=None)
    s3_region: str = Field(default="us-east-1")

    # LLM (OpenAI-compatible endpoint)
    llm_base_url: str = Field(default="http://localhost:11434/v1")
    llm_api_key: str = Field(default="ollama")
    llm_model: str = Field(default="qwen2.5:7b")
    llm_small_model: str = Field(default="qwen2.5:3b")
    llm_mode: Literal["auto", "openai", "offline"] = Field(default="auto")
    llm_timeout_seconds: float = Field(default=90.0)
    llm_max_retries: int = Field(default=3)
    llm_batch_size: int = Field(default=5, ge=1, le=20)
    llm_max_budget_usd: float = Field(default=2.50, ge=0.0)
    llm_enrich_min_records: int = Field(default=550, ge=1)
    llm_review_confidence_threshold: float = Field(default=0.72, ge=0.0, le=1.0)

    # Per-1M-token reference pricing (USD) for transparent cost accounting
    llm_large_input_cost_per_m: float = Field(default=0.40)
    llm_large_cached_cost_per_m: float = Field(default=0.10)
    llm_large_output_cost_per_m: float = Field(default=1.60)
    llm_small_input_cost_per_m: float = Field(default=0.10)
    llm_small_cached_cost_per_m: float = Field(default=0.01)
    llm_small_output_cost_per_m: float = Field(default=0.40)

    # Embeddings
    embedding_backend: Literal["auto", "openai", "fastembed", "local_svd"] = Field(default="auto")
    embedding_base_url: str | None = Field(default=None)
    embedding_api_key: str | None = Field(default=None)
    embedding_model: str = Field(default="text-embedding-3-small")
    embedding_dim: int = Field(default=384, ge=64, le=4096)

    # Freshness SLAs (hours)
    freshness_fresh_hours: float = Field(default=48.0)
    freshness_stale_hours: float = Field(default=168.0)

    # Ingestion
    checkpoint_every_n: int = Field(default=250, ge=1)
    quarantine_dir: Path = Field(default=Path("data/quarantine"))

    # MCP RBAC
    mcp_default_role: Literal["public", "recruiter", "hr_admin"] = Field(default="public")
    mcp_tokens_json: str = Field(default="{}")

    # Paths
    data_dir: Path = Field(default=Path("data"))
    output_dir: Path = Field(default=Path("outputs"))
    models_dir: Path = Field(default=Path("models"))
    eval_dir: Path = Field(default=Path("eval"))

    def parse_mcp_tokens(self) -> dict[str, str]:
        """Parse MCP_TOKENS_JSON safely."""
        if not self.mcp_tokens_json or not self.mcp_tokens_json.strip():
            return {}
        raw = json.loads(self.mcp_tokens_json)
        if not isinstance(raw, dict):
            return {}
        return {str(k): str(v) for k, v in raw.items()}

    def model_pricing_per_m(self, model: str) -> tuple[float, float, float]:
        """Return (input_usd, cached_input_usd, output_usd) per 1M tokens."""
        m = model.lower()
        if model == self.llm_small_model or any(
            tok in m for tok in ("3b", "1.5b", "mini", "flash-lite", "haiku", "8b-instant")
        ):
            # Keep gpt-4.1-mini on large tier if explicitly configured as llm_model
            if model == self.llm_model and model != self.llm_small_model:
                return (
                    self.llm_large_input_cost_per_m,
                    self.llm_large_cached_cost_per_m,
                    self.llm_large_output_cost_per_m,
                )
            return (
                self.llm_small_input_cost_per_m,
                self.llm_small_cached_cost_per_m,
                self.llm_small_output_cost_per_m,
            )
        return (
            self.llm_large_input_cost_per_m,
            self.llm_large_cached_cost_per_m,
            self.llm_large_output_cost_per_m,
        )

    @property
    def is_postgres(self) -> bool:
        return self.database_url.startswith(("postgresql", "postgres"))


def load_settings(**overrides: object) -> Settings:
    """Instantiate Settings with optional explicit overrides."""
    return Settings(**overrides)
