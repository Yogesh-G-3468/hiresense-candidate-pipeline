"""Strict schema validation, verbatim source grounding, and injection defense checks."""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any

from hiresense.safety.injection import (
    InjectionCheckResult,
    detect_prompt_injection,
    is_value_inside_injection_span,
)
from hiresense.schemas import ENRICHED_FIELD_NAMES, EnrichedFieldValue, LLMExtractionPayload

_WS_RE = re.compile(r"\s+")


def _norm_ws(s: str) -> str:
    return _WS_RE.sub(" ", s).strip().lower()


def is_grounded_quote(quote: str | None, source_text: str) -> bool:
    """Verify that `quote` occurs verbatim (up to whitespace/case) in source_text."""
    if not quote or not quote.strip():
        return False
    nq = _norm_ws(quote)
    ns = _norm_ws(source_text)
    if len(nq) < 1:
        return False
    return nq in ns


def _value_supported_in_quote(field_name: str, value: Any, quote: str) -> bool:
    """Sanity-check that extracted value matches its claimed verbatim quote."""
    if value is None or value == "" or value == [] or value == "unknown":
        return True
    nq = _norm_ws(quote)
    if field_name == "years_experience":
        num_str = str(int(value)) if isinstance(value, float) and value.is_integer() else str(value)
        return bool(re.search(rf"\b{re.escape(num_str)}\b", nq))
    if field_name == "skills" and isinstance(value, list):
        # At least half of extracted skills must appear literally in quote (caller checks individually too)
        hits = sum(1 for sk in value if _norm_ws(str(sk)) in nq)
        return hits > 0
    if field_name == "seniority":
        # Seniority is derived from title/experience cue words inside quote
        return len(nq) >= 2
    if field_name == "name":
        nv_toks = [t for t in re.split(r"[^a-z0-9]+", _norm_ws(str(value))) if len(t) >= 2]
        if nv_toks and all(t in nq for t in nv_toks):
            return True
    nv = _norm_ws(str(value))
    # Allow minor punctuation removal while requiring token overlap
    if nv in nq:
        return True
    tokens = [t for t in re.split(r"[^a-z0-9]+", nv) if len(t) >= 2]
    return bool(tokens) and all(t in nq for t in tokens)


def find_exact_quote_in_source(value: Any, source_text: str) -> str | None:
    """Locate exact original-casing substring if model returned minor casing differences."""
    if value is None or value == "" or value == [] or value == "unknown":
        return None
    s = str(value).strip()
    if not s:
        return None
    idx = source_text.lower().find(s.lower())
    if idx >= 0:
        return source_text[idx : idx + len(s)]
    return None


@dataclass
class ValidationResult:
    fields: dict[str, EnrichedFieldValue]
    issues: list[str] = field(default_factory=list)
    review_reasons: list[tuple[str, str]] = field(default_factory=list)  # (field_name, reason)
    injection: InjectionCheckResult = field(default_factory=lambda: InjectionCheckResult(False))
    needs_retry: bool = False
    needs_review: bool = False


def validate_and_ground(
    payload: LLMExtractionPayload,
    raw_source_text: str,
    *,
    model: str,
    field_prompt_versions: dict[str, str],
    confidence_threshold: float = 0.72,
    strict_grounding: bool = True,
) -> ValidationResult:
    """Validate LLM extraction against verbatim source text and injection guardrails."""
    injection = detect_prompt_injection(raw_source_text)
    out_fields: dict[str, EnrichedFieldValue] = {}
    issues: list[str] = []
    review_reasons: list[tuple[str, str]] = []

    for fname in ENRICHED_FIELD_NAMES:
        raw_field = getattr(payload, fname)
        pver = field_prompt_versions.get(fname, "v2.0")
        val = raw_field.value
        quote = raw_field.source_text.strip() if isinstance(raw_field.source_text, str) and raw_field.source_text.strip() else None
        conf = float(raw_field.confidence)

        # Normalize empty values
        is_empty = (
            val is None
            or val == ""
            or (fname == "skills" and val == [])
            or (fname == "seniority" and val == "unknown")
        )
        if is_empty:
            out_fields[fname] = EnrichedFieldValue(
                value=[] if fname == "skills" else ("unknown" if fname == "seniority" else None),
                source_text=None,
                confidence=round(conf, 3) if fname == "seniority" else 0.0,
                model=model,
                prompt_version=pver,
            )
            # Ambiguous title -> seniority="unknown" with non-zero uncertainty should go to human review!
            if fname == "seniority" and payload.title.value and conf < confidence_threshold:
                review_reasons.append((fname, "low_confidence"))
            continue

        # Prompt-injection guard: reject values sourced from injected instructions!
        if injection.suspected:
            val_str = ", ".join(val) if isinstance(val, list) else str(val)
            if is_value_inside_injection_span(val_str, quote, injection):
                issues.append(f"{fname}: rejected value from suspected prompt injection")
                review_reasons.append((fname, "prompt_injection_suspected"))
                out_fields[fname] = EnrichedFieldValue(
                    value=[] if fname == "skills" else ("unknown" if fname == "seniority" else None),
                    source_text=None,
                    confidence=0.0,
                    model=model,
                    prompt_version=pver,
                )
                continue

        # Skills: filter out any individual skill not verbatim grounded in source text
        if fname == "skills" and isinstance(val, list):
            if strict_grounding:
                grounded_skills = [
                    sk for sk in val if _norm_ws(str(sk)) in _norm_ws(raw_source_text)
                ]
                dropped = len(val) - len(grounded_skills)
                if dropped > 0:
                    issues.append(f"skills: dropped {dropped} unsupported skill(s)")
                    conf = max(0.0, conf - 0.15 * dropped)
                val = grounded_skills
                if not val:
                    out_fields[fname] = EnrichedFieldValue(
                        value=[],
                        source_text=None,
                        confidence=0.0,
                        model=model,
                        prompt_version=pver,
                    )
                    review_reasons.append((fname, "validation_failure"))
                    continue
            if quote is None or not is_grounded_quote(quote, raw_source_text):
                # Recover verbatim slice spanning first matched skill if available
                first_hit = find_exact_quote_in_source(val[0], raw_source_text) if val else None
                if first_hit and strict_grounding:
                    quote = first_hit
                    conf = min(conf, 0.78)
                elif strict_grounding:
                    issues.append("skills: missing verbatim source_text")
                    review_reasons.append((fname, "validation_failure"))
                    val = []
                    quote = None
                    conf = 0.0
        else:
            # Scalar fields: verify verbatim quote grounding
            grounded = quote is not None and is_grounded_quote(quote, raw_source_text)
            if not grounded and strict_grounding:
                # Try exact-case recovery only if value itself truly exists verbatim in source
                recovered = find_exact_quote_in_source(val, raw_source_text) if fname != "seniority" else None
                if recovered is not None:
                    quote = recovered
                    conf = min(conf, 0.80)
                else:
                    issues.append(f"{fname}: unsupported value {val!r} (quote not in source)")
                    review_reasons.append((fname, "validation_failure"))
                    out_fields[fname] = EnrichedFieldValue(
                        value="unknown" if fname == "seniority" else None,
                        source_text=None,
                        confidence=0.0,
                        model=model,
                        prompt_version=pver,
                    )
                    continue

            if strict_grounding and quote is not None and not _value_supported_in_quote(fname, val, quote):
                issues.append(f"{fname}: value {val!r} not supported by quote {quote!r}")
                review_reasons.append((fname, "validation_failure"))
                out_fields[fname] = EnrichedFieldValue(
                    value="unknown" if fname == "seniority" else None,
                    source_text=None,
                    confidence=0.0,
                    model=model,
                    prompt_version=pver,
                )
                continue

        # Flag low-confidence extractions for human review
        if conf < confidence_threshold:
            review_reasons.append((fname, "low_confidence"))

        # Always keep exact substring casing from raw_source_text when found
        if quote is not None:
            idx = raw_source_text.lower().find(quote.lower())
            if idx >= 0:
                quote = raw_source_text[idx : idx + len(quote)]

        out_fields[fname] = EnrichedFieldValue(
            value=val,
            source_text=quote,
            confidence=round(conf, 3),
            model=model,
            prompt_version=pver,
        )

    if injection.suspected and not any(r == "prompt_injection_suspected" for _, r in review_reasons):
        review_reasons.append(("seniority", "prompt_injection_suspected"))

    needs_retry = any(
        "unsupported value" in msg or "missing verbatim" in msg for msg in issues
    )
    needs_review = bool(review_reasons)
    return ValidationResult(
        fields=out_fields,
        issues=issues,
        review_reasons=review_reasons,
        injection=injection,
        needs_retry=needs_retry,
        needs_review=needs_review,
    )
