"""Per-provider freshness computation and SLA classification."""

from __future__ import annotations

from datetime import UTC, datetime

from sqlalchemy import func, select
from sqlalchemy.orm import Session

from hiresense.schemas import FreshnessReport
from hiresense.storage.models import ProviderFreshness, QuarantineRow, SourceRecord

PROVIDERS: tuple[str, ...] = ("provider_a", "provider_b", "provider_c")


def compute_provider_freshness(
    session: Session,
    *,
    fresh_hours: float = 48.0,
    stale_hours: float = 168.0,
    reference_time: datetime | None = None,
    run_id: str | None = None,
) -> list[FreshnessReport]:
    """Recompute and persist freshness SLA status for every provider."""
    now = reference_time or datetime.now(UTC)
    reports: list[FreshnessReport] = []

    for provider in PROVIDERS:
        active_count = session.scalar(
            select(func.count()).select_from(SourceRecord).where(
                SourceRecord.provider == provider,
                SourceRecord.is_deleted.is_(False),
            )
        ) or 0
        deleted_count = session.scalar(
            select(func.count()).select_from(SourceRecord).where(
                SourceRecord.provider == provider,
                SourceRecord.is_deleted.is_(True),
            )
        ) or 0
        quarantined_count = session.scalar(
            select(func.count()).select_from(QuarantineRow).where(
                QuarantineRow.provider == provider
            )
        ) or 0
        max_date_str = session.scalar(
            select(func.max(SourceRecord.source_updated_at)).where(
                SourceRecord.provider == provider,
                SourceRecord.is_deleted.is_(False),
            )
        )
        last_ingested = session.scalar(
            select(func.max(SourceRecord.last_seen_at)).where(
                SourceRecord.provider == provider
            )
        )

        staleness_hours: float | None = None
        lag_days: float | None = None
        sla_status = "EMPTY"

        if active_count > 0 and max_date_str:
            max_dt = datetime.fromisoformat(f"{max_date_str}T23:59:59+00:00")
            staleness_hours = round(max(0.0, (now - max_dt).total_seconds() / 3600.0), 2)
            lag_days = round(staleness_hours / 24.0, 2)
            if staleness_hours <= fresh_hours:
                sla_status = "FRESH"
            elif staleness_hours <= stale_hours:
                sla_status = "STALE"
            else:
                sla_status = "CRITICAL"
        elif active_count > 0:
            sla_status = "STALE"

        row = session.get(ProviderFreshness, provider)
        if row is None:
            row = ProviderFreshness(provider=provider)
            session.add(row)
        row.last_ingested_at = last_ingested
        row.max_source_updated_at = max_date_str
        row.staleness_hours = staleness_hours
        row.lag_days = lag_days
        row.sla_status = sla_status
        row.active_record_count = int(active_count)
        row.deleted_record_count = int(deleted_count)
        row.quarantined_record_count = int(quarantined_count)
        if run_id is not None:
            row.last_run_id = run_id

        reports.append(
            FreshnessReport(
                provider=provider,
                last_ingested_at=last_ingested.isoformat() if last_ingested else None,
                max_source_updated_at=max_date_str,
                staleness_hours=staleness_hours,
                lag_days=lag_days,
                sla_status=sla_status,  # type: ignore[arg-type]
                active_record_count=int(active_count),
                deleted_record_count=int(deleted_count),
                quarantined_record_count=int(quarantined_count),
            )
        )
    session.flush()
    return reports
