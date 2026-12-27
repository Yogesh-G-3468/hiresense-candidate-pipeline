"""Canonical Pydantic schemas for ingestion, enrichment, outputs, and agent access."""

from __future__ import annotations

import datetime as dt
import re
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator

ProviderName = Literal["provider_a", "provider_b", "provider_c"]
SeniorityLevel = Literal["junior", "mid", "senior", "lead", "unknown"]
ENRICHED_FIELD_NAMES: tuple[str, ...] = (
    "name",
    "city",
    "company",
    "title",
    "seniority",
    "skills",
    "years_experience",
)
VALID_SENIORITY: frozenset[str] = frozenset({"junior", "mid", "senior", "lead", "unknown"})
DATE_RE = re.compile(r"^\d{4}-\d{2}-\d{2}$")


def validate_iso_date(value: Any) -> str | None:
    """Strictly validate YYYY-MM-DD dates; return None if blank."""
    if value is None:
        return None
    text = str(value).strip()
    if not text:
        return None
    if not DATE_RE.match(text):
        raise ValueError(f"Invalid date format (expected YYYY-MM-DD): {text!r}")
    dt.date.fromisoformat(text)  # rejects e.g. 2025-02-30
    return text


def coerce_bool(value: Any) -> bool:
    """Parse boolean `deleted` flag from JSON or CSV."""
    if isinstance(value, bool):
        return value
    if value is None:
        return False
    s = str(value).strip().lower()
    if s in ("true", "1", "yes"):
        return True
    if s in ("", "false", "0", "no"):
        return False
    raise ValueError(f"Invalid boolean flag: {value!r}")


class BaseProviderRecord(BaseModel):
    """Common attributes across all three providers (only record_id is mandatory)."""

    model_config = ConfigDict(extra="allow", str_strip_whitespace=True)

    record_id: str = Field(min_length=1, max_length=128)
    updated_at: str | None = None
    deleted: bool = False

    @field_validator("record_id", mode="before")
    @classmethod
    def _clean_record_id(cls, v: Any) -> str:
        if v is None or isinstance(v, bool):
            raise ValueError("record_id is required")
        s = str(v).strip()
        if not s:
            raise ValueError("record_id cannot be empty")
        return s

    @field_validator("updated_at", mode="before")
    @classmethod
    def _check_date(cls, v: Any) -> str | None:
        return validate_iso_date(v)

    @field_validator("deleted", mode="before")
    @classmethod
    def _check_deleted(cls, v: Any) -> bool:
        return coerce_bool(v)


class ProviderARecord(BaseProviderRecord):
    full_name: str | None = None
    email: str | None = None
    phone: str | None = None
    location: str | None = None
    current_company: str | None = None
    current_title: str | None = None
    skills: list[str] | str | None = None

    @field_validator("skills", mode="before")
    @classmethod
    def _normalize_skills(cls, v: Any) -> list[str] | None:
        if v is None or v == "":
            return None
        if isinstance(v, list):
            return [str(item).strip() for item in v if str(item).strip()]
        if isinstance(v, str):
            return [part.strip() for part in re.split(r"[,;|]", v) if part.strip()]
        raise ValueError(f"Invalid skills type: {type(v).__name__}")


class ProviderBRecord(BaseProviderRecord):
    name: str | None = None
    email: str | None = None
    phone: str | None = None
    city: str | None = None
    employer: str | None = None
    designation: str | None = None
    resume_text: str | None = None


class ProviderCRecord(BaseProviderRecord):
    text: str | None = None


class EnrichedFieldValue(BaseModel):
    """Per-field enriched output with full provenance and grounding metadata."""

    value: Any = None
    source_text: str | None = None
    confidence: float = Field(default=0.0, ge=0.0, le=1.0)
    model: str
    prompt_version: str


class RawFieldExtraction(BaseModel):
    """Schema requested from the LLM for a single field."""

    value: Any = None
    source_text: str | None = None
    confidence: float = Field(default=0.5, ge=0.0, le=1.0)


class LLMExtractionPayload(BaseModel):
    """Strict structured output parsed from LLM responses."""

    model_config = ConfigDict(extra="ignore")

    record_id: str | None = None
    name: RawFieldExtraction = Field(default_factory=RawFieldExtraction)
    city: RawFieldExtraction = Field(default_factory=RawFieldExtraction)
    company: RawFieldExtraction = Field(default_factory=RawFieldExtraction)
    title: RawFieldExtraction = Field(default_factory=RawFieldExtraction)
    seniority: RawFieldExtraction = Field(
        default_factory=lambda: RawFieldExtraction(value="unknown", confidence=0.0)
    )
    skills: RawFieldExtraction = Field(
        default_factory=lambda: RawFieldExtraction(value=[], confidence=0.0)
    )
    years_experience: RawFieldExtraction = Field(default_factory=RawFieldExtraction)

    @field_validator("name", "city", "company", "title", "seniority", "skills", "years_experience", mode="before")
    @classmethod
    def _coerce_raw_field(cls, v: Any, info: Any) -> Any:
        """Handle real-world LLM JSON variations: bare null or bare scalar values."""
        fname = getattr(info, "field_name", "")
        if v is None:
            default_val: Any = [] if fname == "skills" else ("unknown" if fname == "seniority" else None)
            return {"value": default_val, "source_text": None, "confidence": 0.0}
        if isinstance(v, (dict, RawFieldExtraction)):
            return v
        # Bare string/number/list emitted directly instead of {"value": ...}
        return {"value": v, "source_text": None, "confidence": 0.5}

    @field_validator("seniority", mode="after")
    @classmethod
    def _validate_seniority(cls, f: RawFieldExtraction) -> RawFieldExtraction:
        if f.value is None or str(f.value).strip() == "":
            f.value = "unknown"
            return f
        norm = str(f.value).strip().lower()
        aliases = {
            "entry": "junior",
            "jr": "junior",
            "intern": "junior",
            "associate": "unknown",
            "intermediate": "mid",
            "middle": "mid",
            "sr": "senior",
            "staff": "lead",
            "principal": "lead",
            "tech lead": "lead",
            "technical lead": "lead",
            "architect": "lead",
        }
        if norm in VALID_SENIORITY:
            f.value = norm
        elif norm in aliases:
            f.value = aliases[norm]
        else:
            f.value = "unknown"
            f.confidence = min(f.confidence, 0.3)
        return f

    @field_validator("years_experience", mode="after")
    @classmethod
    def _validate_years(cls, f: RawFieldExtraction) -> RawFieldExtraction:
        if f.value is None or str(f.value).strip() == "":
            f.value = None
            return f
        try:
            num = float(str(f.value).replace("+", "").replace("years", "").replace("yrs", "").strip())
        except (ValueError, TypeError):
            f.value = None
            f.confidence = 0.0
            return f
        if num < 0 or num > 60:
            f.value = None
            f.confidence = 0.0
            return f
        f.value = int(num) if num.is_integer() else round(num, 1)
        return f

    @field_validator("skills", mode="after")
    @classmethod
    def _validate_skills(cls, f: RawFieldExtraction) -> RawFieldExtraction:
        if f.value is None or f.value == "":
            f.value = []
            return f
        if isinstance(f.value, str):
            items = [s.strip() for s in re.split(r"[,;|]", f.value) if s.strip()]
        elif isinstance(f.value, list):
            items = [str(s).strip() for s in f.value if str(s).strip()]
        else:
            items = []
        # Deduplicate preserving order
        seen: set[str] = set()
        deduped: list[str] = []
        for item in items:
            key = item.lower()
            if key not in seen:
                seen.add(key)
                deduped.append(item)
        f.value = deduped
        return f


class EnrichedRecordOutput(BaseModel):
    """Exact contract for rows written to outputs/enriched.jsonl."""

    provider: ProviderName
    record_id: str
    name: EnrichedFieldValue
    city: EnrichedFieldValue
    company: EnrichedFieldValue
    title: EnrichedFieldValue
    seniority: EnrichedFieldValue
    skills: EnrichedFieldValue
    years_experience: EnrichedFieldValue
    prompt_injection_suspected: bool = False
    needs_review: bool = False


class FreshnessReport(BaseModel):
    provider: str
    last_ingested_at: str | None
    max_source_updated_at: str | None
    staleness_hours: float | None
    lag_days: float | None
    sla_status: Literal["FRESH", "STALE", "CRITICAL", "EMPTY"]
    active_record_count: int
    deleted_record_count: int
    quarantined_record_count: int
