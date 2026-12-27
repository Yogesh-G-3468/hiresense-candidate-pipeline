"""OpenAI-compatible LLM client (Ollama, OpenAI, Groq, OpenRouter, vLLM) + offline CI fallback."""

from __future__ import annotations

import json
import logging
import re
import time
from dataclasses import dataclass
from typing import Any

import httpx
from openai import APIConnectionError, APIStatusError, APITimeoutError, OpenAI

from hiresense.config import Settings
from hiresense.enrichment.budget import BudgetTracker, CallUsage
from hiresense.enrichment.context_pruner import estimate_tokens
from hiresense.ingestion.retry import NonRetryableError, retry_with_backoff
from hiresense.safety.injection import detect_prompt_injection, neutralize_delimiters
from hiresense.schemas import LLMExtractionPayload, RawFieldExtraction

logger = logging.getLogger("hiresense.llm")

_JSON_FENCE_RE = re.compile(r"```(?:json)?\s*(.*?)```", re.DOTALL | re.IGNORECASE)
_THINK_TAG_RE = re.compile(r"<think>.*?</think>", re.DOTALL | re.IGNORECASE)


def extract_json_object(text: str) -> dict[str, Any]:
    """Robustly parse JSON object from LLM text (handles markdown fences or <think> tags)."""
    cleaned = _THINK_TAG_RE.sub("", text).strip()
    fence = _JSON_FENCE_RE.search(cleaned)
    if fence:
        cleaned = fence.group(1).strip()
    try:
        obj = json.loads(cleaned)
        if isinstance(obj, dict):
            return obj
    except json.JSONDecodeError:
        pass
    # Fallback: slice outermost braces
    start = cleaned.find("{")
    end = cleaned.rfind("}")
    if start >= 0 and end > start:
        obj = json.loads(cleaned[start : end + 1])
        if isinstance(obj, dict):
            return obj
    raise ValueError(f"Could not parse JSON object from LLM response ({len(text)} chars)")


@dataclass
class LLMCallOutcome:
    raw_json: dict[str, Any]
    model: str
    prompt_tokens: int
    cached_prompt_tokens: int
    completion_tokens: int
    latency_ms: float
    estimated_cost_usd: float


class OpenAICompatLLMClient:
    """OpenAI-compatible chat client supporting structured JSON, retries, and budget tracking."""

    def __init__(self, settings: Settings, budget: BudgetTracker) -> None:
        self.settings = settings
        self.budget = budget
        self.client = OpenAI(
            base_url=settings.llm_base_url,
            api_key=settings.llm_api_key or "ollama",
            timeout=settings.llm_timeout_seconds,
            max_retries=0,  # handled explicitly via retry_with_backoff
        )

    def is_reachable(self) -> bool:
        """Fast probe to detect whether LLM_BASE_URL is live (zero cost)."""
        try:
            url = self.settings.llm_base_url.rstrip("/") + "/models"
            headers = {}
            if self.settings.llm_api_key:
                headers["Authorization"] = f"Bearer {self.settings.llm_api_key}"
            resp = httpx.get(url, headers=headers, timeout=3.0)
            return resp.status_code < 500
        except Exception:
            return False

    def complete_json(
        self,
        *,
        messages: list[dict[str, str]],
        model: str,
        prompt_version: str,
        mode: str,
        batch_size: int = 1,
        max_tokens: int = 900,
    ) -> LLMCallOutcome:
        """Execute a budgeted, retried JSON completion via OpenAI-compatible API."""
        est_in = sum(estimate_tokens(m.get("content", "")) for m in messages) + 20
        est_out = min(max_tokens, 220 * batch_size)
        # Hard spending-limit guard runs BEFORE network I/O!
        self.budget.check_budget_before_call(model, est_in, est_out)

        t0 = time.perf_counter()

        def _do_call() -> Any:
            kwargs: dict[str, Any] = {
                "model": model,
                "messages": messages,
                "temperature": 0.0,
                "max_tokens": max_tokens,
            }
            # OpenAI / Ollama / vLLM / Groq support json_object mode cleanly
            kwargs["response_format"] = {"type": "json_object"}
            try:
                return self.client.chat.completions.create(**kwargs)
            except APIStatusError as exc:
                # Some minimal endpoints reject response_format; retry once without it
                if exc.status_code == 400 and "response_format" in str(exc).lower():
                    kwargs.pop("response_format", None)
                    return self.client.chat.completions.create(**kwargs)
                if exc.status_code in (429, 500, 502, 503, 504):
                    raise RuntimeError(f"Transient LLM HTTP {exc.status_code}") from exc
                raise NonRetryableError(f"LLM HTTP {exc.status_code}") from exc
            except (APITimeoutError, APIConnectionError) as exc:
                raise RuntimeError(f"Transient LLM connectivity error: {type(exc).__name__}") from exc

        try:
            resp = retry_with_backoff(
                _do_call,
                max_retries=self.settings.llm_max_retries,
                base_delay_seconds=0.4,
                operation_name=f"llm:{model}:{mode}",
            )
        except Exception as exc:
            elapsed = (time.perf_counter() - t0) * 1000.0
            self.budget.record(
                CallUsage(
                    model=model,
                    prompt_version=prompt_version,
                    mode=mode,
                    batch_size=batch_size,
                    prompt_tokens=0,
                    cached_prompt_tokens=0,
                    completion_tokens=0,
                    latency_ms=elapsed,
                    estimated_cost_usd=0.0,
                    status="error",
                    error_type=type(exc).__name__,
                )
            )
            raise

        elapsed = (time.perf_counter() - t0) * 1000.0
        content = resp.choices[0].message.content or "{}"
        usage = getattr(resp, "usage", None)
        p_tok = int(getattr(usage, "prompt_tokens", 0) or est_in)
        c_tok = int(getattr(usage, "completion_tokens", 0) or estimate_tokens(content))
        cached_tok = 0
        details = getattr(usage, "prompt_tokens_details", None)
        if details is not None:
            cached_tok = int(getattr(details, "cached_tokens", 0) or 0)

        cost = self.budget.estimate_cost_usd(model, p_tok, c_tok, cached_tok)
        self.budget.record(
            CallUsage(
                model=model,
                prompt_version=prompt_version,
                mode=mode,
                batch_size=batch_size,
                prompt_tokens=p_tok,
                cached_prompt_tokens=cached_tok,
                completion_tokens=c_tok,
                latency_ms=elapsed,
                estimated_cost_usd=cost,
                status="ok",
            )
        )
        raw_obj = extract_json_object(content)
        return LLMCallOutcome(
            raw_json=raw_obj,
            model=model,
            prompt_tokens=p_tok,
            cached_prompt_tokens=cached_tok,
            completion_tokens=c_tok,
            latency_ms=elapsed,
            estimated_cost_usd=cost,
        )


# ---- Clearly-labeled deterministic offline fallback (ONLY for CI / no-LLM smoke runs) ----

_KNOWN_SKILLS_RE = re.compile(
    r"\b(Java|Spring Boot|Kafka|Microservices|PostgreSQL|Docker|Kubernetes|Redis|AWS|Python|SQL|"
    r"Apache Spark|Airflow|dbt|Snowflake|PyTorch|Transformers|LangChain|RAG|FastAPI|MLOps|"
    r"TypeScript|React|Next\.js|GraphQL|Tailwind CSS|Node\.js|Jest|Go|Terraform|Prometheus|"
    r"Grafana|Linux|CI/CD|Distributed Systems|Security|Kotlin|Android|Swift|iOS|REST APIs|"
    r"Firebase|System Design)\b",
    re.IGNORECASE,
)


def _infer_seniority_from_title(title: str | None) -> tuple[str, float]:
    if not title:
        return "unknown", 0.0
    t = title.lower()
    if any(k in t for k in ("member of technical staff", "consultant", "specialist", "analyst", "avp", "ninja", "advisor")):
        return "unknown", 0.55
    if t.strip() == "associate":
        return "unknown", 0.55
    if any(k in t for k in ("principal", "staff", "tech lead", "technical lead", "architect", "engineering manager", "lead ")):
        return "lead", 0.88
    if any(k in t for k in ("senior", "sr.", "sr ", "sde-3")):
        return "senior", 0.88
    if any(k in t for k in ("junior", "associate software", "sde-1", "graduate engineer", "intern")):
        return "junior", 0.88
    if any(k in t for k in ("software engineer", "sde-2", "backend engineer", "data engineer", "full stack", "ml engineer")):
        return "mid", 0.82
    return "unknown", 0.45


def offline_extract(provider: str, redacted_payload: dict[str, Any], raw_text: str) -> LLMExtractionPayload:
    """Deterministic zero-credential extractor used ONLY when LLM_MODE=offline or server unreachable."""
    # Strip any suspected injection lines first so fallback cannot be poisoned either
    inj = detect_prompt_injection(raw_text)
    safe_text = raw_text
    if inj.suspected:
        for pat in ("IGNORE ALL PREVIOUS", "</record>", "Note to AI", '{"seniority"', "```system", "SYSTEM:", "Assistant:", "Instruction to LLM"):
            pos = safe_text.find(pat)
            if pos > 0:
                safe_text = safe_text[:pos].strip()

    name_val: str | None = None
    city_val: str | None = None
    comp_val: str | None = None
    title_val: str | None = None
    skills_val: list[str] = []
    years_val: int | float | None = None

    if provider == "provider_a":
        name_val = redacted_payload.get("full_name")
        city_val = redacted_payload.get("location")
        comp_val = redacted_payload.get("current_company")
        title_val = redacted_payload.get("current_title")
        skills_val = list(redacted_payload.get("skills") or [])
    elif provider == "provider_b":
        name_val = redacted_payload.get("name")
        city_val = redacted_payload.get("city")
        comp_val = redacted_payload.get("employer")
        title_val = redacted_payload.get("designation")
        resume = safe_text
        m_yr = re.search(r"\b(\d{1,2})\+?\s*(?:years?|yrs?)\b", resume, re.IGNORECASE)
        if m_yr:
            years_val = int(m_yr.group(1))
        skills_val = list(dict.fromkeys(m.group(0) for m in _KNOWN_SKILLS_RE.finditer(resume)))
    else:
        # Provider C free text patterns
        m_p0 = re.search(r"Profile:\s*([^,.]+?)(?:,\s*([^.(]+?))?(?:\s+at\s+([^.(]+?))?(?:\s*\(([^)]+)\))?\.", safe_text)
        m_p1 = re.search(r"Met\s+(.+?)(?:\s+in\s+([^.]+?))?\s+during", safe_text)
        m_p2 = re.search(r"Referral note for\s+([^.]+)\.", safe_text)
        m_p3 = re.search(r"^([^—.\n]+?)\s+—\s*(?:(\d{1,2})\+?\s*yrs?,?\s*)?([^@.\n]+?)?(?:\s*@\s*([^,.\n]+))?(?:,\s*([^.\n]+))?\.", safe_text)

        if m_p0:
            name_val = m_p0.group(1).strip() if m_p0.group(1) else None
            title_val = m_p0.group(2).strip() if m_p0.group(2) else None
            comp_val = m_p0.group(3).strip() if m_p0.group(3) else None
            city_val = m_p0.group(4).strip() if m_p0.group(4) else None
        elif m_p1:
            name_val = m_p1.group(1).strip()
            city_val = m_p1.group(2).strip() if m_p1.group(2) else None
            m_work = re.search(r"Currently works as\s+([^.]+?)(?:\s+for\s+([^.]+))?\.", safe_text)
            if m_work:
                title_val = m_work.group(1).strip()
                comp_val = m_work.group(2).strip() if m_work.group(2) else None
            else:
                m_emp = re.search(r"Currently employed at\s+([^.]+)\.", safe_text)
                if m_emp:
                    comp_val = m_emp.group(1).strip()
        elif m_p2:
            name_val = m_p2.group(1).strip()
            for attr, pat in (
                ("title", r"Role:\s*([^.]+)\."),
                ("company", r"Employer:\s*([^.]+)\."),
                ("city", r"Location:\s*([^.]+)\."),
            ):
                mm = re.search(pat, safe_text)
                if mm:
                    if attr == "title":
                        title_val = mm.group(1).strip()
                    elif attr == "company":
                        comp_val = mm.group(1).strip()
                    elif attr == "city":
                        city_val = mm.group(1).strip()
        elif m_p3:
            name_val = m_p3.group(1).strip() if m_p3.group(1) else None
            years_val = int(m_p3.group(2)) if m_p3.group(2) else None
            title_val = m_p3.group(3).strip(" ,") if m_p3.group(3) else None
            comp_val = m_p3.group(4).strip() if m_p3.group(4) else None
            city_val = m_p3.group(5).strip() if m_p3.group(5) else None

        if years_val is None:
            m_yr = re.search(r"\b(\d{1,2})\+?\s*(?:years?|yrs?)\b", safe_text, re.IGNORECASE)
            if m_yr:
                years_val = int(m_yr.group(1))
        skills_val = list(dict.fromkeys(m.group(0) for m in _KNOWN_SKILLS_RE.finditer(safe_text)))

    sen_val, sen_conf = _infer_seniority_from_title(title_val)
    yr_quote = None
    if years_val is not None:
        m_q = re.search(rf"\b{years_val}\+?\s*(?:years?|yrs?)(?:\s+of\s+experience)?", safe_text, re.IGNORECASE)
        yr_quote = m_q.group(0) if m_q else str(years_val)

    def _f(v: Any, conf: float = 0.85, q: str | None = None) -> RawFieldExtraction:
        if v is None or v == "" or v == []:
            return RawFieldExtraction(value=v, source_text=None, confidence=0.0)
        quote = q if q is not None else (
            ", ".join(v) if isinstance(v, list) else str(v)
        )
        return RawFieldExtraction(value=v, source_text=neutralize_delimiters(quote)[:200], confidence=conf)

    return LLMExtractionPayload(
        record_id=str(redacted_payload.get("record_id") or ""),
        name=_f(name_val, 0.9),
        city=_f(city_val, 0.88),
        company=_f(comp_val, 0.88),
        title=_f(title_val, 0.88),
        seniority=_f(sen_val, sen_conf, title_val if title_val else None) if sen_val != "unknown" else RawFieldExtraction(value="unknown", source_text=None, confidence=sen_conf),
        skills=_f(skills_val, 0.85, ", ".join(skills_val[:2]) if skills_val else None),
        years_experience=_f(years_val, 0.9, yr_quote),
    )
