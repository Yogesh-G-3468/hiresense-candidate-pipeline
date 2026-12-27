"""Human review queue & correction proposal approval workflow (survives reprocessing)."""

from __future__ import annotations

import json
from datetime import UTC, datetime
from typing import Any

from sqlalchemy import and_, select

from hiresense.er.resolver import _build_golden_profile_for_keys
from hiresense.storage.db import DatabaseManager
from hiresense.storage.models import (
    AuditLog,
    CorrectionProposal,
    EnrichedField,
    EntityLink,
    PersonEntity,
    ReviewQueueItem,
)


def list_pending_reviews(db: DatabaseManager, *, limit: int = 50) -> list[dict[str, Any]]:
    with db.session() as session:
        rows = list(
            session.scalars(
                select(ReviewQueueItem)
                .where(ReviewQueueItem.status == "pending")
                .order_by(ReviewQueueItem.created_at.asc())
                .limit(limit)
            )
        )
        return [
            {
                "review_id": r.review_id,
                "provider": r.provider,
                "record_id": r.record_id,
                "field_name": r.field_name,
                "proposed_value": json.loads(r.proposed_value_json),
                "source_text_quote": r.source_text_quote,
                "confidence": r.confidence,
                "reason": r.reason,
                "status": r.status,
            }
            for r in rows
        ]


def decide_review_item(
    db: DatabaseManager,
    review_id: str,
    *,
    decision: str,  # "approved" | "rejected" | "edited"
    reviewer_id: str,
    override_value: Any = None,
    note: str = "",
) -> dict[str, Any]:
    """Apply a human decision to a review item or MCP correction proposal with durable override."""
    if decision not in ("approved", "rejected", "edited"):
        raise ValueError(f"Invalid decision: {decision!r}")

    with db.session() as session:
        item = session.get(ReviewQueueItem, review_id)
        proposal = session.get(CorrectionProposal, review_id)
        if item is None and proposal is None:
            raise ValueError(f"Review item / proposal not found: {review_id}")

        now = datetime.now(UTC)
        final_value: Any
        if decision == "edited":
            final_value = override_value
        elif proposal is not None:
            final_value = json.loads(proposal.proposed_value_json)
        else:
            assert item is not None
            final_value = json.loads(item.proposed_value_json)

        if item is not None:
            item.status = decision
            item.reviewer_decision_json = json.dumps(final_value, ensure_ascii=False)
            item.reviewer_id = reviewer_id
            item.reviewer_note = note
            item.decided_at = now

        affected_person_ids: set[str] = set()

        # If this is a correction proposal from an agent, apply ONLY now upon human approval!
        if proposal is not None:
            proposal.status = "approved" if decision in ("approved", "edited") else "rejected"
            proposal.reviewer_id = reviewer_id
            proposal.reviewer_note = note
            proposal.decided_at = now
            if decision in ("approved", "edited"):
                affected_person_ids.add(proposal.person_id)
                # Anchor override onto the first linked active record of this person so it survives reprocessing!
                first_link = session.scalar(
                    select(EntityLink).where(
                        EntityLink.person_id == proposal.person_id,
                        EntityLink.is_active.is_(True),
                    )
                )
                if first_link is not None:
                    _write_human_override(
                        session,
                        provider=first_link.provider,
                        record_id=first_link.record_id,
                        field_name=proposal.field_name,
                        value=final_value,
                        source_quote=proposal.evidence_quote,
                        reviewer_id=reviewer_id,
                    )
                else:
                    pe = session.get(PersonEntity, proposal.person_id)
                    if pe is not None:
                        _apply_direct_person_field(pe, proposal.field_name, final_value)
        elif item is not None and decision in ("approved", "edited"):
            _write_human_override(
                session,
                provider=item.provider,
                record_id=item.record_id,
                field_name=item.field_name,
                value=final_value,
                source_quote=item.source_text_quote,
                reviewer_id=reviewer_id,
            )
            link = session.scalar(
                select(EntityLink).where(
                    EntityLink.provider == item.provider,
                    EntityLink.record_id == item.record_id,
                    EntityLink.is_active.is_(True),
                )
            )
            if link is not None:
                affected_person_ids.add(link.person_id)

        # Rebuild affected golden profiles immediately
        for pid in affected_person_ids:
            keys = [
                (ln.provider, ln.record_id)
                for ln in session.scalars(
                    select(EntityLink).where(
                        EntityLink.person_id == pid,
                        EntityLink.is_active.is_(True),
                    )
                )
            ]
            if keys:
                _build_golden_profile_for_keys(session, pid, keys)

        session.add(
            AuditLog(
                actor=reviewer_id,
                role="reviewer",
                action=f"review_{decision}",
                target_id=review_id,
                details_json=json.dumps({
                    "affected_person_ids": sorted(affected_person_ids),
                    "final_value": final_value,
                    "note": note,
                }, ensure_ascii=False),
            )
        )
        return {
            "review_id": review_id,
            "decision": decision,
            "applied_value": final_value if decision in ("approved", "edited") else None,
            "affected_person_ids": sorted(affected_person_ids),
        }


def _write_human_override(
    session: Any,
    *,
    provider: str,
    record_id: str,
    field_name: str,
    value: Any,
    source_quote: str | None,
    reviewer_id: str,
) -> None:
    existing = session.scalar(
        select(EnrichedField).where(
            and_(
                EnrichedField.provider == provider,
                EnrichedField.record_id == record_id,
                EnrichedField.field_name == field_name,
                EnrichedField.is_current.is_(True),
            )
        )
    )
    input_hash = existing.input_hash if existing is not None else "human_override"
    if existing is not None:
        existing.is_current = False
    session.add(
        EnrichedField(
            provider=provider,
            record_id=record_id,
            field_name=field_name,
            field_value_json=json.dumps(value, ensure_ascii=False),
            source_text_quote=source_quote,
            confidence=1.0,
            ground_verified=True,
            model=f"human:{reviewer_id}",
            prompt_version="human-review-v1",
            input_hash=input_hash,
            origin="human_override",
            is_current=True,
        )
    )


def _apply_direct_person_field(pe: PersonEntity, field_name: str, value: Any) -> None:
    if field_name == "name":
        pe.canonical_name = str(value) if value else None
    elif field_name == "city":
        pe.canonical_city = str(value) if value else None
    elif field_name == "company":
        pe.canonical_company = str(value) if value else None
    elif field_name == "title":
        pe.canonical_title = str(value) if value else None
    elif field_name == "seniority":
        pe.canonical_seniority = str(value or "unknown")
    elif field_name == "skills":
        pe.canonical_skills_json = json.dumps(value if isinstance(value, list) else [], ensure_ascii=False)
    elif field_name == "years_experience":
        pe.canonical_years_experience = float(value) if value is not None else None
