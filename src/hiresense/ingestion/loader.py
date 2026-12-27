"""Incremental, resumable, idempotent raw ingestion loader."""

from __future__ import annotations

import csv
import hashlib
import io
import json
import logging
import re
import uuid
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from sqlalchemy.orm import Session

from hiresense.config import Settings
from hiresense.ingestion.freshness import compute_provider_freshness
from hiresense.ingestion.retry import retry_with_backoff
from hiresense.ingestion.validators import parse_csv_line, parse_jsonl_line
from hiresense.safety.injection import detect_prompt_injection
from hiresense.safety.redaction import redact_text, strip_contact_fields
from hiresense.schemas import FreshnessReport, ProviderName
from hiresense.storage.db import DatabaseManager
from hiresense.storage.models import (
    IngestionCheckpoint,
    IngestionRun,
    QuarantineRow,
    RawObject,
    RecordContact,
    RecordVersion,
    SourceRecord,
)
from hiresense.storage.object_store import ObjectStore

logger = logging.getLogger("hiresense.ingestion")

PROVIDER_FILES: list[tuple[ProviderName, str, str]] = [
    ("provider_a", "provider_a.jsonl", "jsonl"),
    ("provider_b", "provider_b.csv", "csv"),
    ("provider_c", "provider_c.jsonl", "jsonl"),
]


class SimulatedIngestionFailure(RuntimeError):
    """Raised intentionally by tests to verify checkpoint recovery."""


@dataclass
class IngestionResult:
    run_id: str
    records_seen: int = 0
    records_inserted: int = 0
    records_updated: int = 0
    records_skipped: int = 0
    records_late: int = 0
    records_deleted: int = 0
    records_quarantined: int = 0
    resumed_from_checkpoint: bool = False
    freshness: list[FreshnessReport] = field(default_factory=list)


def _canonical_content_hash(payload: dict[str, Any]) -> str:
    """Stable SHA-256 hash of normalized record content (excluding ingest timestamp)."""
    stable = {k: v for k, v in sorted(payload.items()) if k not in {"_raw_line"}}
    blob = json.dumps(stable, sort_keys=True, ensure_ascii=False, separators=(",", ":"))
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()


def _normalize_email_for_hash(email: str | None) -> str | None:
    if not email:
        return None
    s = email.strip().lower()
    return hashlib.sha256(s.encode("utf-8")).hexdigest() if "@" in s else None


def _normalize_phone_for_hash(phone: str | None) -> str | None:
    if not phone:
        return None
    digits = re.sub(r"\D", "", phone)
    if len(digits) < 7:
        return None
    last10 = digits[-10:]
    return hashlib.sha256(last10.encode("utf-8")).hexdigest()


def _extract_untrusted_text(provider: ProviderName, payload: dict[str, Any]) -> str:
    parts: list[str] = []
    if provider == "provider_a":
        for k in ("full_name", "current_title", "current_company", "location"):
            if payload.get(k):
                parts.append(str(payload[k]))
        skills = payload.get("skills")
        if isinstance(skills, list):
            parts.extend(str(s) for s in skills)
    elif provider == "provider_b":
        for k in ("name", "designation", "employer", "city", "resume_text"):
            if payload.get(k):
                parts.append(str(payload[k]))
    else:
        if payload.get("text"):
            parts.append(str(payload["text"]))
    return "\n".join(parts)


def _write_quarantine_file(quarantine_dir: Path, run_id: str, provider: str, entry: dict[str, Any]) -> None:
    out_dir = quarantine_dir / run_id
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / f"{provider}.jsonl"
    with path.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(entry, ensure_ascii=False) + "\n")


def _record_quarantine(
    session: Session,
    settings: Settings,
    *,
    run_id: str,
    provider: str,
    raw_file: str,
    line_number: int,
    reason_code: str,
    error_detail: str,
    raw_line: str,
    record_id_hint: str | None,
) -> None:
    redacted_raw = redact_text(raw_line)[:2000]
    row = QuarantineRow(
        run_id=run_id,
        provider=provider,
        raw_file=raw_file,
        line_number=line_number,
        record_id_hint=record_id_hint,
        reason_code=reason_code,
        error_detail=redact_text(error_detail)[:1000],
        raw_payload_redacted=redacted_raw,
    )
    session.add(row)
    _write_quarantine_file(
        settings.quarantine_dir,
        run_id,
        provider,
        {
            "run_id": run_id,
            "provider": provider,
            "raw_file": raw_file,
            "line_number": line_number,
            "record_id_hint": record_id_hint,
            "reason_code": reason_code,
            "error_detail": redact_text(error_detail)[:1000],
            "raw_payload_redacted": redacted_raw,
        },
    )


def _is_late_record(existing_date: str | None, incoming_date: str | None) -> bool:
    """True when incoming record carries a strictly older YYYY-MM-DD date than stored."""
    if not existing_date or not incoming_date:
        return False
    return incoming_date < existing_date


def _apply_record(
    session: Session,
    *,
    run_id: str,
    provider: ProviderName,
    payload: dict[str, Any],
    raw_object_key: str,
    result: IngestionResult,
) -> None:
    record_id = str(payload["record_id"])
    content_hash = _canonical_content_hash(payload)
    incoming_date: str | None = payload.get("updated_at")
    is_deleted = bool(payload.get("deleted", False))

    email = payload.get("email")
    phone = payload.get("phone")
    redacted_payload = strip_contact_fields(payload)
    redacted_json = json.dumps(redacted_payload, sort_keys=True, ensure_ascii=False)
    inj = detect_prompt_injection(_extract_untrusted_text(provider, redacted_payload))
    now = datetime.now(UTC)

    existing = session.get(SourceRecord, (provider, record_id))

    if existing is None:
        rec = SourceRecord(
            provider=provider,
            record_id=record_id,
            content_hash=content_hash,
            source_updated_at=incoming_date,
            is_deleted=is_deleted,
            deleted_at=now if is_deleted else None,
            raw_object_key=raw_object_key,
            redacted_payload_json=redacted_json,
            has_email=bool(email),
            has_phone=bool(phone),
            email_hash=_normalize_email_for_hash(email),
            phone_hash=_normalize_phone_for_hash(phone),
            injection_suspected=inj.suspected,
            first_seen_at=now,
            last_seen_at=now,
            last_run_id=run_id,
        )
        session.add(rec)
        session.flush()
        if email or phone:
            session.add(
                RecordContact(
                    provider=provider,
                    record_id=record_id,
                    email=str(email).strip() if email else None,
                    phone=str(phone).strip() if phone else None,
                    updated_at=now,
                )
            )
        session.add(
            RecordVersion(
                provider=provider,
                record_id=record_id,
                content_hash=content_hash,
                source_updated_at=incoming_date,
                change_type="deleted" if is_deleted else "new",
                snapshot_redacted_json=redacted_json,
                run_id=run_id,
                recorded_at=now,
            )
        )
        if is_deleted:
            result.records_deleted += 1
        else:
            result.records_inserted += 1
        return

    # Existing record: check exact duplicate first
    if existing.content_hash == content_hash and existing.is_deleted == is_deleted:
        existing.last_seen_at = now
        result.records_skipped += 1
        return

    # Late record check (never overwrite newer state, unless it's a valid newer/same-date tombstone)
    if _is_late_record(existing.source_updated_at, incoming_date):
        session.add(
            RecordVersion(
                provider=provider,
                record_id=record_id,
                content_hash=content_hash,
                source_updated_at=incoming_date,
                change_type="late_ignored",
                snapshot_redacted_json=redacted_json,
                run_id=run_id,
                recorded_at=now,
            )
        )
        result.records_late += 1
        return

    # Valid update or soft-delete tombstone
    change_type = "deleted" if is_deleted else "changed"
    existing.content_hash = content_hash
    if incoming_date:
        existing.source_updated_at = incoming_date
    existing.is_deleted = is_deleted
    existing.deleted_at = now if is_deleted else None
    existing.raw_object_key = raw_object_key
    existing.redacted_payload_json = redacted_json
    existing.has_email = bool(email)
    existing.has_phone = bool(phone)
    existing.email_hash = _normalize_email_for_hash(email)
    existing.phone_hash = _normalize_phone_for_hash(phone)
    existing.injection_suspected = inj.suspected
    existing.last_seen_at = now
    existing.last_run_id = run_id

    if not is_deleted and (email or phone):
        contact = session.get(RecordContact, (provider, record_id))
        if contact is None:
            session.add(
                RecordContact(
                    provider=provider,
                    record_id=record_id,
                    email=str(email).strip() if email else None,
                    phone=str(phone).strip() if phone else None,
                    updated_at=now,
                )
            )
        else:
            contact.email = str(email).strip() if email else contact.email
            contact.phone = str(phone).strip() if phone else contact.phone
            contact.updated_at = now
    elif is_deleted:
        # Remove live PII on tombstone delete while preserving lineage in record_versions (redacted)
        contact = session.get(RecordContact, (provider, record_id))
        if contact is not None:
            session.delete(contact)

    session.add(
        RecordVersion(
            provider=provider,
            record_id=record_id,
            content_hash=content_hash,
            source_updated_at=incoming_date,
            change_type=change_type,
            snapshot_redacted_json=redacted_json,
            run_id=run_id,
            recorded_at=now,
        )
    )
    if is_deleted:
        result.records_deleted += 1
    else:
        result.records_updated += 1


def ingest_directory(
    input_dir: Path,
    db: DatabaseManager,
    object_store: ObjectStore,
    settings: Settings,
    *,
    run_id: str | None = None,
    batch_tag: str = "base",
    include_updates: bool = True,
    fail_after_n_lines: int | None = None,
    reference_time: datetime | None = None,
) -> IngestionResult:
    """Ingest a provider delivery folder (and optional `updates/` subfolder) idempotently."""
    rid = run_id or f"run-{datetime.now(UTC).strftime('%Y%m%d%H%M%S')}-{uuid.uuid4().hex[:8]}"
    result = IngestionResult(run_id=rid)
    input_dir = Path(input_dir)

    with db.session() as session:
        run_row = IngestionRun(run_id=rid, input_dir=str(input_dir), status="running")
        session.add(run_row)

    # Order deliveries chronologically: base first, then updates/ if present
    deliveries: list[tuple[str, Path]] = [(batch_tag, input_dir)]
    updates_dir = input_dir / "updates"
    if include_updates and updates_dir.is_dir():
        deliveries.append((f"{batch_tag}_updates", updates_dir))

    global_processed_this_call = 0
    try:
        for tag, folder in deliveries:
            for provider, filename, fmt in PROVIDER_FILES:
                file_path = folder / filename
                if not file_path.exists():
                    continue
                raw_bytes = retry_with_backoff(
                    file_path.read_bytes,
                    max_retries=3,
                    operation_name=f"read:{file_path.name}",
                )
                file_sha = hashlib.sha256(raw_bytes).hexdigest()
                object_key = f"raw/{provider}/{tag}/{file_sha[:12]}_{filename}"
                content_type = "application/x-ndjson" if fmt == "jsonl" else "text/csv"

                meta = retry_with_backoff(
                    lambda k=object_key, b=raw_bytes, ct=content_type, p=provider, bt=tag: object_store.put_object(
                        key=k, data=b, content_type=ct, metadata={"provider": p, "batch": bt}
                    ),
                    max_retries=3,
                    operation_name=f"s3_put:{object_key}",
                )

                checkpoint_id = hashlib.sha256(
                    f"{provider}:{tag}:{filename}:{file_sha}".encode()
                ).hexdigest()[:40]

                text_content = raw_bytes.decode("utf-8", errors="replace")
                lines = text_content.splitlines()

                with db.session() as session:
                    if session.get(RawObject, meta.key) is None:
                        session.add(
                            RawObject(
                                object_key=meta.key,
                                bucket=meta.bucket,
                                provider=provider,
                                sha256=meta.sha256,
                                byte_size=meta.byte_size,
                                row_count=max(0, len(lines) - (1 if fmt == "csv" else 0)),
                            )
                        )
                    cp = session.get(IngestionCheckpoint, checkpoint_id)
                    if cp is None:
                        cp = IngestionCheckpoint(
                            checkpoint_id=checkpoint_id,
                            provider=provider,
                            source_file=str(file_path),
                            file_sha256=file_sha,
                            last_line_number=0,
                            completed=False,
                        )
                        session.add(cp)
                        session.flush()
                    start_line = cp.last_line_number
                    already_done = cp.completed

                if already_done:
                    logger.info(
                        "Skipping already-completed file %s (sha=%s)",
                        file_path,
                        file_sha[:12],
                    )
                    continue

                if start_line > 0:
                    result.resumed_from_checkpoint = True
                    logger.info("Resuming %s from line %d", file_path, start_line + 1)

                csv_header: list[str] | None = None
                if fmt == "csv":
                    if not lines:
                        continue
                    csv_header = next(csv.reader(io.StringIO(lines[0])))
                    data_start_idx = max(1, start_line)
                else:
                    data_start_idx = start_line

                # Process in checkpointed batches so failures resume cleanly with zero duplicates
                chunk_size = settings.checkpoint_every_n
                idx = data_start_idx
                total_lines = len(lines)
                while idx < total_lines:
                    end_idx = min(total_lines, idx + chunk_size)
                    with db.session() as session:
                        for line_idx in range(idx, end_idx):
                            line_no = line_idx + 1
                            raw_line = lines[line_idx]
                            if not raw_line.strip():
                                continue
                            result.records_seen += 1
                            global_processed_this_call += 1

                            if fmt == "jsonl":
                                outcome = parse_jsonl_line(provider, raw_line)
                            else:
                                assert csv_header is not None
                                outcome = parse_csv_line(provider, csv_header, raw_line)

                            if not outcome.ok or outcome.payload is None:
                                result.records_quarantined += 1
                                _record_quarantine(
                                    session,
                                    settings,
                                    run_id=rid,
                                    provider=provider,
                                    raw_file=str(file_path),
                                    line_number=line_no,
                                    reason_code=outcome.reason_code or "INVALID_SCHEMA",
                                    error_detail=outcome.error_detail or "Unknown parse error",
                                    raw_line=raw_line,
                                    record_id_hint=outcome.record_id_hint,
                                )
                            else:
                                _apply_record(
                                    session,
                                    run_id=rid,
                                    provider=provider,
                                    payload=outcome.payload,
                                    raw_object_key=meta.key,
                                    result=result,
                                )

                            if (
                                fail_after_n_lines is not None
                                and global_processed_this_call >= fail_after_n_lines
                            ):
                                # Commit checkpoint up to last line before the simulated crash
                                cp_row = session.get(IngestionCheckpoint, checkpoint_id)
                                if cp_row is not None:
                                    cp_row.last_line_number = line_idx
                                    cp_row.updated_at = datetime.now(UTC)
                                session.commit()
                                raise SimulatedIngestionFailure(
                                    f"Simulated failure after {global_processed_this_call} lines"
                                )

                        cp_row = session.get(IngestionCheckpoint, checkpoint_id)
                        if cp_row is not None:
                            cp_row.last_line_number = end_idx
                            cp_row.completed = end_idx >= total_lines
                            cp_row.updated_at = datetime.now(UTC)
                    idx = end_idx

        with db.session() as session:
            freshness = compute_provider_freshness(
                session,
                fresh_hours=settings.freshness_fresh_hours,
                stale_hours=settings.freshness_stale_hours,
                reference_time=reference_time,
                run_id=rid,
            )
            result.freshness = freshness
            run_row = session.get(IngestionRun, rid)
            if run_row is not None:
                run_row.status = "succeeded"
                run_row.finished_at = datetime.now(UTC)
                run_row.records_seen = result.records_seen
                run_row.records_inserted = result.records_inserted
                run_row.records_updated = result.records_updated
                run_row.records_skipped = result.records_skipped
                run_row.records_late = result.records_late
                run_row.records_deleted = result.records_deleted
                run_row.records_quarantined = result.records_quarantined
        return result
    except Exception as exc:
        with db.session() as session:
            run_row = session.get(IngestionRun, rid)
            if run_row is not None:
                run_row.status = "failed"
                run_row.finished_at = datetime.now(UTC)
                run_row.error_message = redact_text(str(exc))[:1000]
                run_row.records_seen = result.records_seen
                run_row.records_inserted = result.records_inserted
                run_row.records_updated = result.records_updated
                run_row.records_skipped = result.records_skipped
                run_row.records_late = result.records_late
                run_row.records_deleted = result.records_deleted
                run_row.records_quarantined = result.records_quarantined
        raise
