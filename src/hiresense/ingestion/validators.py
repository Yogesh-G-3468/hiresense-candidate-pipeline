"""Strict per-provider raw row parsing and validation."""

from __future__ import annotations

import csv
import io
import json
from dataclasses import dataclass
from typing import Any

from pydantic import ValidationError

from hiresense.schemas import (
    BaseProviderRecord,
    ProviderARecord,
    ProviderBRecord,
    ProviderCRecord,
    ProviderName,
)

PROVIDER_MODELS: dict[ProviderName, type[BaseProviderRecord]] = {
    "provider_a": ProviderARecord,
    "provider_b": ProviderBRecord,
    "provider_c": ProviderCRecord,
}

EXPECTED_CSV_COLUMNS: frozenset[str] = frozenset(
    {"record_id", "name", "email", "phone", "city", "employer", "designation", "resume_text", "updated_at", "deleted"}
)


@dataclass
class ParseOutcome:
    ok: bool
    record: BaseProviderRecord | None = None
    payload: dict[str, Any] | None = None
    reason_code: str | None = None
    error_detail: str | None = None
    record_id_hint: str | None = None


def parse_jsonl_line(provider: ProviderName, raw_line: str) -> ParseOutcome:
    """Parse and validate a single JSONL line."""
    try:
        obj = json.loads(raw_line)
    except json.JSONDecodeError as exc:
        return ParseOutcome(
            ok=False,
            reason_code="INVALID_JSON",
            error_detail=str(exc),
        )
    if not isinstance(obj, dict):
        return ParseOutcome(
            ok=False,
            reason_code="INVALID_SCHEMA",
            error_detail=f"Expected JSON object, got {type(obj).__name__}",
        )
    return _validate_dict(provider, obj)


def parse_csv_line(
    provider: ProviderName,
    header: list[str],
    raw_line: str,
) -> ParseOutcome:
    """Parse and validate a single CSV row against the header, catching broken quotes/columns."""
    try:
        reader = csv.reader(io.StringIO(raw_line), strict=True)
        values = next(reader, None)
    except csv.Error as exc:
        return ParseOutcome(
            ok=False,
            reason_code="MALFORMED_CSV",
            error_detail=str(exc),
        )
    if values is None:
        return ParseOutcome(ok=False, reason_code="EMPTY_ROW", error_detail="Empty CSV line")
    if len(values) != len(header):
        hint = values[0].strip() if values and values[0].strip() else None
        return ParseOutcome(
            ok=False,
            reason_code="MALFORMED_CSV",
            error_detail=f"Column count mismatch: expected {len(header)}, got {len(values)}",
            record_id_hint=hint,
        )
    obj = {h.strip(): (v if v != "" else None) for h, v in zip(header, values, strict=True)}
    return _validate_dict(provider, obj)


def _validate_dict(provider: ProviderName, obj: dict[str, Any]) -> ParseOutcome:
    hint_raw = obj.get("record_id")
    hint = str(hint_raw).strip() if hint_raw is not None and str(hint_raw).strip() else None
    model = PROVIDER_MODELS[provider]
    try:
        rec = model.model_validate(obj)
    except ValidationError as exc:
        first_err = exc.errors()[0] if exc.errors() else {}
        loc = ".".join(str(x) for x in first_err.get("loc", []))
        msg = str(first_err.get("msg", str(exc)))
        if "record_id" in loc:
            reason = "MISSING_RECORD_ID"
        elif "updated_at" in loc:
            reason = "INVALID_DATE"
        else:
            reason = "INVALID_SCHEMA"
        return ParseOutcome(
            ok=False,
            reason_code=reason,
            error_detail=f"{loc}: {msg}",
            record_id_hint=hint,
        )
    payload = rec.model_dump(mode="json")
    return ParseOutcome(ok=True, record=rec, payload=payload, record_id_hint=rec.record_id)
