"""Tests for idempotent ingestion, checkpoint resume, retry, quarantine, updates, freshness, and S3 store."""

from __future__ import annotations

import datetime as dt
import json
from pathlib import Path

import pytest
from sqlalchemy import func, select

from hiresense.config import Settings
from hiresense.ingestion.freshness import compute_provider_freshness
from hiresense.ingestion.loader import SimulatedIngestionFailure, ingest_directory
from hiresense.ingestion.retry import NonRetryableError, retry_with_backoff
from hiresense.storage.db import DatabaseManager
from hiresense.storage.models import QuarantineRow, RecordContact, RecordVersion, SourceRecord
from hiresense.storage.object_store import LocalS3Store


def test_idempotent_rerun_creates_no_duplicates(
    mini_dataset_dir: Path, tmp_db: DatabaseManager, tmp_store: LocalS3Store, tmp_settings: Settings
) -> None:
    r1 = ingest_directory(mini_dataset_dir, tmp_db, tmp_store, tmp_settings, include_updates=False)
    assert r1.records_inserted > 0
    assert r1.records_quarantined >= 10

    with tmp_db.session() as session:
        count_after_1 = session.scalar(select(func.count()).select_from(SourceRecord))
        q_after_1 = session.scalar(select(func.count()).select_from(QuarantineRow))

    # Exact rerun must skip file via checkpoint and insert zero duplicates
    r2 = ingest_directory(mini_dataset_dir, tmp_db, tmp_store, tmp_settings, include_updates=False)
    assert r2.records_inserted == 0
    assert r2.records_updated == 0
    assert r2.records_quarantined == 0

    with tmp_db.session() as session:
        count_after_2 = session.scalar(select(func.count()).select_from(SourceRecord))
        q_after_2 = session.scalar(select(func.count()).select_from(QuarantineRow))
    assert count_after_2 == count_after_1
    assert q_after_2 == q_after_1


def test_checkpoint_resume_after_midfile_failure(
    tmp_path: Path, tmp_db: DatabaseManager, tmp_store: LocalS3Store, tmp_settings: Settings
) -> None:
    inp = tmp_path / "resume_in"
    inp.mkdir()
    lines = [
        json.dumps({"record_id": f"A-{i:04d}", "full_name": f"User {i}", "updated_at": "2026-12-20"})
        for i in range(120)
    ]
    (inp / "provider_a.jsonl").write_text("\n".join(lines) + "\n", encoding="utf-8")

    with pytest.raises(SimulatedIngestionFailure):
        ingest_directory(inp, tmp_db, tmp_store, tmp_settings, include_updates=False, fail_after_n_lines=73)

    r_resume = ingest_directory(inp, tmp_db, tmp_store, tmp_settings, include_updates=False)
    assert r_resume.resumed_from_checkpoint is True

    with tmp_db.session() as session:
        total = session.scalar(select(func.count()).select_from(SourceRecord))
    assert total == 120


def test_retry_with_backoff_succeeds_and_skips_non_retryable() -> None:
    attempts = {"n": 0}
    sleeps: list[float] = []

    def flaky() -> str:
        attempts["n"] += 1
        if attempts["n"] < 3:
            raise RuntimeError("transient 503")
        return "ok"

    assert retry_with_backoff(flaky, max_retries=3, base_delay_seconds=0.1, sleep_fn=sleeps.append) == "ok"
    assert attempts["n"] == 3
    assert len(sleeps) == 2

    def fatal() -> None:
        raise NonRetryableError("bad schema")

    with pytest.raises(NonRetryableError):
        retry_with_backoff(fatal, max_retries=3, sleep_fn=sleeps.append)


def test_quarantine_captures_corrupt_json_csv_missing_id_and_bad_dates(
    mini_dataset_dir: Path, tmp_db: DatabaseManager, tmp_store: LocalS3Store, tmp_settings: Settings
) -> None:
    ingest_directory(mini_dataset_dir, tmp_db, tmp_store, tmp_settings, include_updates=False)
    with tmp_db.session() as session:
        reasons = {r for r in session.scalars(select(QuarantineRow.reason_code))}
    assert "INVALID_JSON" in reasons
    assert "MALFORMED_CSV" in reasons
    assert "MISSING_RECORD_ID" in reasons
    assert "INVALID_DATE" in reasons
    # Raw file manifests must also exist in S3-style local object store
    objs = tmp_store.list_objects("raw/")
    assert any("provider_a.jsonl" in k for k in objs)
    assert any("provider_b.csv" in k for k in objs)
    assert any("provider_c.jsonl" in k for k in objs)


def test_updates_handle_new_changed_repeated_late_and_deleted(
    tmp_path: Path, tmp_db: DatabaseManager, tmp_store: LocalS3Store, tmp_settings: Settings
) -> None:
    base = tmp_path / "upd_test"
    upd = base / "updates"
    upd.mkdir(parents=True)

    (base / "provider_a.jsonl").write_text(
        "\n".join([
            json.dumps({"record_id": "A-1", "full_name": "Riya Sen", "current_company": "Infosys", "email": "riya@example.com", "updated_at": "2026-12-10"}),
            json.dumps({"record_id": "A-2", "full_name": "Arjun Dev", "current_company": "Google", "updated_at": "2026-12-15"}),
            json.dumps({"record_id": "A-3", "full_name": "Kiran Rao", "current_company": "Meta", "email": "kiran@example.com", "updated_at": "2026-12-10"}),
            json.dumps({"record_id": "A-4", "full_name": "Same User", "current_company": "TCS", "updated_at": "2026-12-10"}),
        ]) + "\n",
        encoding="utf-8",
    )
    (upd / "provider_a.jsonl").write_text(
        "\n".join([
            json.dumps({"record_id": "A-1", "full_name": "Riya Sen", "current_company": "Google", "email": "riya@example.com", "updated_at": "2026-12-20"}),  # changed
            json.dumps({"record_id": "A-2", "full_name": "Arjun Dev", "current_company": "STALE_CORP", "updated_at": "2026-12-01"}),  # late!
            json.dumps({"record_id": "A-3", "deleted": True, "updated_at": "2026-12-21"}),  # deleted!
            json.dumps({"record_id": "A-4", "full_name": "Same User", "current_company": "TCS", "updated_at": "2026-12-10"}),  # repeated!
            json.dumps({"record_id": "A-5", "full_name": "New Hire", "current_company": "Stripe", "updated_at": "2026-12-22"}),  # new!
        ]) + "\n",
        encoding="utf-8",
    )

    res = ingest_directory(base, tmp_db, tmp_store, tmp_settings, include_updates=True)
    assert res.records_inserted == 5
    assert res.records_updated == 1
    assert res.records_late == 1
    assert res.records_deleted == 1
    assert res.records_skipped == 1

    with tmp_db.session() as session:
        a1 = session.get(SourceRecord, ("provider_a", "A-1"))
        assert a1 is not None and json.loads(a1.redacted_payload_json)["current_company"] == "Google"
        a2 = session.get(SourceRecord, ("provider_a", "A-2"))
        assert a2 is not None and json.loads(a2.redacted_payload_json)["current_company"] == "Google"  # NOT overwritten by late record!
        a3 = session.get(SourceRecord, ("provider_a", "A-3"))
        assert a3 is not None and a3.is_deleted is True
        assert session.get(RecordContact, ("provider_a", "A-3")) is None  # live PII purged on delete!
        late_log = list(
            session.scalars(select(RecordVersion).where(RecordVersion.record_id == "A-2", RecordVersion.change_type == "late_ignored"))
        )
        assert len(late_log) == 1


def test_freshness_sla_classification(
    tmp_path: Path, tmp_db: DatabaseManager, tmp_store: LocalS3Store, tmp_settings: Settings
) -> None:
    d = tmp_path / "fresh"
    d.mkdir()
    (d / "provider_a.jsonl").write_text(
        json.dumps({"record_id": "A-1", "updated_at": "2026-12-26"}) + "\n", encoding="utf-8"
    )
    (d / "provider_c.jsonl").write_text(
        json.dumps({"record_id": "C-1", "text": "Old note", "updated_at": "2026-12-01"}) + "\n", encoding="utf-8"
    )
    ingest_directory(d, tmp_db, tmp_store, tmp_settings, include_updates=False)
    ref = dt.datetime(2026, 12, 27, 12, 0, tzinfo=dt.UTC)
    with tmp_db.session() as session:
        reports = {r.provider: r for r in compute_provider_freshness(session, reference_time=ref)}
    assert reports["provider_a"].sla_status == "FRESH"
    assert reports["provider_b"].sla_status == "EMPTY"
    assert reports["provider_c"].sla_status == "CRITICAL"
