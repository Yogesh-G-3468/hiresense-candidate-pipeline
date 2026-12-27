"""Hard spending-limit enforcement and token/cost accounting for LLM calls."""

from __future__ import annotations

import threading
from dataclasses import dataclass

from hiresense.config import Settings
from hiresense.ingestion.retry import NonRetryableError
from hiresense.storage.db import DatabaseManager
from hiresense.storage.models import LLMUsageLedger


class BudgetExceededError(NonRetryableError):
    """Raised BEFORE issuing an LLM call when projected spend would exceed the cap."""


@dataclass
class CallUsage:
    model: str
    prompt_version: str
    mode: str
    batch_size: int
    prompt_tokens: int
    cached_prompt_tokens: int
    completion_tokens: int
    latency_ms: float
    estimated_cost_usd: float
    status: str = "ok"
    error_type: str | None = None


class BudgetTracker:
    """Thread-safe budget guard checking every request against LLM_MAX_BUDGET_USD."""

    def __init__(
        self,
        settings: Settings,
        run_id: str,
        db: DatabaseManager | None = None,
        max_budget_usd: float | None = None,
    ) -> None:
        self.settings = settings
        self.run_id = run_id
        self.db = db
        self.max_budget_usd = settings.llm_max_budget_usd if max_budget_usd is None else max_budget_usd
        self._lock = threading.Lock()
        self.spent_usd: float = 0.0
        self.total_prompt_tokens: int = 0
        self.total_cached_tokens: int = 0
        self.total_completion_tokens: int = 0
        self.total_calls: int = 0
        self.total_latency_ms: float = 0.0

    def estimate_cost_usd(
        self,
        model: str,
        prompt_tokens: int,
        completion_tokens: int,
        cached_prompt_tokens: int = 0,
    ) -> float:
        """Compute USD cost using reference per-1M pricing with prompt-cache discount."""
        in_price, cached_price, out_price = self.settings.model_pricing_per_m(model)
        uncached_in = max(0, prompt_tokens - cached_prompt_tokens)
        cost = (
            (uncached_in * in_price)
            + (cached_prompt_tokens * cached_price)
            + (completion_tokens * out_price)
        ) / 1_000_000.0
        return round(cost, 8)

    def check_budget_before_call(
        self,
        model: str,
        estimated_prompt_tokens: int,
        estimated_completion_tokens: int,
    ) -> float:
        """Abort before making an API call if projected spend exceeds max_budget_usd."""
        projected = self.estimate_cost_usd(
            model=model,
            prompt_tokens=estimated_prompt_tokens,
            completion_tokens=estimated_completion_tokens,
        )
        with self._lock:
            if self.spent_usd + projected > self.max_budget_usd:
                raise BudgetExceededError(
                    f"Budget cap reached: spent=${self.spent_usd:.6f} + projected=${projected:.6f} "
                    f"> limit=${self.max_budget_usd:.6f} (model={model})"
                )
        return projected

    def record(self, usage: CallUsage) -> None:
        """Update in-memory counters and persist ledger row if DB is configured."""
        with self._lock:
            self.spent_usd += usage.estimated_cost_usd
            self.total_prompt_tokens += usage.prompt_tokens
            self.total_cached_tokens += usage.cached_prompt_tokens
            self.total_completion_tokens += usage.completion_tokens
            self.total_calls += 1
            self.total_latency_ms += usage.latency_ms

        if self.db is not None:
            with self.db.session() as session:
                session.add(
                    LLMUsageLedger(
                        run_id=self.run_id,
                        mode=usage.mode,
                        model=usage.model,
                        prompt_version=usage.prompt_version,
                        batch_size=usage.batch_size,
                        prompt_tokens=usage.prompt_tokens,
                        cached_prompt_tokens=usage.cached_prompt_tokens,
                        completion_tokens=usage.completion_tokens,
                        estimated_cost_usd=usage.estimated_cost_usd,
                        latency_ms=usage.latency_ms,
                        status=usage.status,
                        error_type=usage.error_type,
                    )
                )

    def summary(self) -> dict[str, float | int]:
        with self._lock:
            return {
                "calls": self.total_calls,
                "prompt_tokens": self.total_prompt_tokens,
                "cached_prompt_tokens": self.total_cached_tokens,
                "completion_tokens": self.total_completion_tokens,
                "total_tokens": self.total_prompt_tokens + self.total_completion_tokens,
                "estimated_cost_usd": round(self.spent_usd, 6),
                "max_budget_usd": round(self.max_budget_usd, 6),
                "total_latency_ms": round(self.total_latency_ms, 2),
            }
