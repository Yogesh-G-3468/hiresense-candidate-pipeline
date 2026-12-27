"""SQLAlchemy 2.0 ORM schema compatible with PostgreSQL+pgvector and SQLite."""

from __future__ import annotations

from datetime import UTC, datetime

from sqlalchemy import (
    Boolean,
    DateTime,
    Float,
    ForeignKeyConstraint,
    Index,
    Integer,
    LargeBinary,
    String,
    Text,
    UniqueConstraint,
)
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column


def utcnow() -> datetime:
    return datetime.now(UTC)


class Base(DeclarativeBase):
    pass


class IngestionRun(Base):
    __tablename__ = "ingestion_runs"

    run_id: Mapped[str] = mapped_column(String(64), primary_key=True)
    input_dir: Mapped[str] = mapped_column(String(512))
    status: Mapped[str] = mapped_column(String(32), default="running")
    started_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow)
    finished_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    records_seen: Mapped[int] = mapped_column(Integer, default=0)
    records_inserted: Mapped[int] = mapped_column(Integer, default=0)
    records_updated: Mapped[int] = mapped_column(Integer, default=0)
    records_skipped: Mapped[int] = mapped_column(Integer, default=0)
    records_late: Mapped[int] = mapped_column(Integer, default=0)
    records_deleted: Mapped[int] = mapped_column(Integer, default=0)
    records_quarantined: Mapped[int] = mapped_column(Integer, default=0)
    error_message: Mapped[str | None] = mapped_column(Text, nullable=True)


class IngestionCheckpoint(Base):
    __tablename__ = "ingestion_checkpoints"

    checkpoint_id: Mapped[str] = mapped_column(String(128), primary_key=True)
    provider: Mapped[str] = mapped_column(String(32), index=True)
    source_file: Mapped[str] = mapped_column(String(512))
    file_sha256: Mapped[str] = mapped_column(String(64))
    last_line_number: Mapped[int] = mapped_column(Integer, default=0)
    completed: Mapped[bool] = mapped_column(Boolean, default=False)
    updated_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow)


class RawObject(Base):
    __tablename__ = "raw_objects"

    object_key: Mapped[str] = mapped_column(String(512), primary_key=True)
    bucket: Mapped[str] = mapped_column(String(128))
    provider: Mapped[str] = mapped_column(String(32), index=True)
    sha256: Mapped[str] = mapped_column(String(64))
    byte_size: Mapped[int] = mapped_column(Integer)
    row_count: Mapped[int] = mapped_column(Integer, default=0)
    ingested_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow)


class QuarantineRow(Base):
    __tablename__ = "quarantine_rows"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    run_id: Mapped[str] = mapped_column(String(64), index=True)
    provider: Mapped[str] = mapped_column(String(32), index=True)
    raw_file: Mapped[str] = mapped_column(String(512))
    line_number: Mapped[int] = mapped_column(Integer)
    record_id_hint: Mapped[str | None] = mapped_column(String(128), nullable=True)
    reason_code: Mapped[str] = mapped_column(String(64), index=True)
    error_detail: Mapped[str] = mapped_column(Text)
    raw_payload_redacted: Mapped[str] = mapped_column(Text)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow)


class SourceRecord(Base):
    """Non-PII source record snapshot; contact details live separately in record_contacts."""

    __tablename__ = "source_records"

    provider: Mapped[str] = mapped_column(String(32), primary_key=True)
    record_id: Mapped[str] = mapped_column(String(128), primary_key=True)
    content_hash: Mapped[str] = mapped_column(String(64), index=True)
    source_updated_at: Mapped[str | None] = mapped_column(String(16), nullable=True, index=True)
    is_deleted: Mapped[bool] = mapped_column(Boolean, default=False, index=True)
    deleted_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    raw_object_key: Mapped[str] = mapped_column(String(512))
    redacted_payload_json: Mapped[str] = mapped_column(Text)
    has_email: Mapped[bool] = mapped_column(Boolean, default=False)
    has_phone: Mapped[bool] = mapped_column(Boolean, default=False)
    email_hash: Mapped[str | None] = mapped_column(String(64), nullable=True, index=True)
    phone_hash: Mapped[str | None] = mapped_column(String(64), nullable=True, index=True)
    injection_suspected: Mapped[bool] = mapped_column(Boolean, default=False)
    first_seen_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow)
    last_seen_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow)
    last_run_id: Mapped[str] = mapped_column(String(64))


class RecordContact(Base):
    """Isolated PII table: never joined into LLM prompts or unprivileged MCP responses."""

    __tablename__ = "record_contacts"
    __table_args__ = (
        ForeignKeyConstraint(
            ["provider", "record_id"],
            ["source_records.provider", "source_records.record_id"],
            ondelete="CASCADE",
        ),
    )

    provider: Mapped[str] = mapped_column(String(32), primary_key=True)
    record_id: Mapped[str] = mapped_column(String(128), primary_key=True)
    email: Mapped[str | None] = mapped_column(String(256), nullable=True)
    phone: Mapped[str | None] = mapped_column(String(64), nullable=True)
    updated_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow)


class RecordVersion(Base):
    """Append-only temporal change log including new, changed, late_ignored, and deleted."""

    __tablename__ = "record_versions"

    version_id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    provider: Mapped[str] = mapped_column(String(32), index=True)
    record_id: Mapped[str] = mapped_column(String(128), index=True)
    content_hash: Mapped[str] = mapped_column(String(64))
    source_updated_at: Mapped[str | None] = mapped_column(String(16), nullable=True)
    change_type: Mapped[str] = mapped_column(String(32), index=True)
    snapshot_redacted_json: Mapped[str] = mapped_column(Text)
    run_id: Mapped[str] = mapped_column(String(64))
    recorded_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow)

    __table_args__ = (
        Index("ix_record_versions_key", "provider", "record_id", "recorded_at"),
    )


class ProviderFreshness(Base):
    __tablename__ = "provider_freshness"

    provider: Mapped[str] = mapped_column(String(32), primary_key=True)
    last_ingested_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    max_source_updated_at: Mapped[str | None] = mapped_column(String(16), nullable=True)
    staleness_hours: Mapped[float | None] = mapped_column(Float, nullable=True)
    lag_days: Mapped[float | None] = mapped_column(Float, nullable=True)
    sla_status: Mapped[str] = mapped_column(String(16), default="EMPTY")
    active_record_count: Mapped[int] = mapped_column(Integer, default=0)
    deleted_record_count: Mapped[int] = mapped_column(Integer, default=0)
    quarantined_record_count: Mapped[int] = mapped_column(Integer, default=0)
    last_run_id: Mapped[str | None] = mapped_column(String(64), nullable=True)


class EnrichedField(Base):
    """Per-field enriched value with full model, prompt version, and grounding trace."""

    __tablename__ = "enriched_fields"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    provider: Mapped[str] = mapped_column(String(32), index=True)
    record_id: Mapped[str] = mapped_column(String(128), index=True)
    field_name: Mapped[str] = mapped_column(String(32), index=True)
    field_value_json: Mapped[str] = mapped_column(Text)
    source_text_quote: Mapped[str | None] = mapped_column(Text, nullable=True)
    confidence: Mapped[float] = mapped_column(Float, default=0.0)
    ground_verified: Mapped[bool] = mapped_column(Boolean, default=False)
    model: Mapped[str] = mapped_column(String(128))
    prompt_version: Mapped[str] = mapped_column(String(64))
    input_hash: Mapped[str] = mapped_column(String(64), index=True)
    origin: Mapped[str] = mapped_column(String(32), default="llm")  # llm | human_override | fallback
    is_current: Mapped[bool] = mapped_column(Boolean, default=True, index=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow)

    __table_args__ = (
        Index(
            "ix_enriched_fields_lookup",
            "provider",
            "record_id",
            "field_name",
            "is_current",
        ),
    )


class LLMUsageLedger(Base):
    """Cost & token accounting ledger enforcing hard spending budgets in code."""

    __tablename__ = "llm_usage_ledger"

    call_id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    run_id: Mapped[str] = mapped_column(String(64), index=True)
    mode: Mapped[str] = mapped_column(String(32), index=True)  # baseline | improved | retry
    model: Mapped[str] = mapped_column(String(128))
    prompt_version: Mapped[str] = mapped_column(String(64))
    batch_size: Mapped[int] = mapped_column(Integer, default=1)
    prompt_tokens: Mapped[int] = mapped_column(Integer, default=0)
    cached_prompt_tokens: Mapped[int] = mapped_column(Integer, default=0)
    completion_tokens: Mapped[int] = mapped_column(Integer, default=0)
    estimated_cost_usd: Mapped[float] = mapped_column(Float, default=0.0)
    latency_ms: Mapped[float] = mapped_column(Float, default=0.0)
    status: Mapped[str] = mapped_column(String(32), default="ok")
    error_type: Mapped[str | None] = mapped_column(String(128), nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow)


class ReviewQueueItem(Base):
    """Human review queue whose approved/edited decisions survive reprocessing."""

    __tablename__ = "review_queue"

    review_id: Mapped[str] = mapped_column(String(64), primary_key=True)
    provider: Mapped[str] = mapped_column(String(32), index=True)
    record_id: Mapped[str] = mapped_column(String(128), index=True)
    field_name: Mapped[str] = mapped_column(String(32), index=True)
    proposed_value_json: Mapped[str] = mapped_column(Text)
    source_text_quote: Mapped[str | None] = mapped_column(Text, nullable=True)
    confidence: Mapped[float] = mapped_column(Float, default=0.0)
    reason: Mapped[str] = mapped_column(String(64), index=True)
    status: Mapped[str] = mapped_column(String(32), default="pending", index=True)
    reviewer_decision_json: Mapped[str | None] = mapped_column(Text, nullable=True)
    reviewer_id: Mapped[str | None] = mapped_column(String(128), nullable=True)
    reviewer_note: Mapped[str | None] = mapped_column(Text, nullable=True)
    applies_to_input_hash: Mapped[str | None] = mapped_column(String(64), nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow)
    decided_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)


class PersonEntity(Base):
    """Golden candidate entity assembled from linked active source records."""

    __tablename__ = "person_entities"

    person_id: Mapped[str] = mapped_column(String(64), primary_key=True)
    canonical_name: Mapped[str | None] = mapped_column(String(256), nullable=True, index=True)
    canonical_city: Mapped[str | None] = mapped_column(String(128), nullable=True, index=True)
    canonical_company: Mapped[str | None] = mapped_column(String(256), nullable=True, index=True)
    canonical_title: Mapped[str | None] = mapped_column(String(256), nullable=True)
    canonical_seniority: Mapped[str] = mapped_column(String(32), default="unknown", index=True)
    canonical_skills_json: Mapped[str] = mapped_column(Text, default="[]")
    canonical_years_experience: Mapped[float | None] = mapped_column(Float, nullable=True)
    provenance_json: Mapped[str] = mapped_column(Text, default="{}")
    injection_flagged: Mapped[bool] = mapped_column(Boolean, default=False)
    is_active: Mapped[bool] = mapped_column(Boolean, default=True, index=True)
    merge_version: Mapped[int] = mapped_column(Integer, default=1)
    updated_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow)


class EntityLink(Base):
    """Current link from (provider, record_id) -> person_id with match explanation."""

    __tablename__ = "entity_links"
    __table_args__ = (
        UniqueConstraint("provider", "record_id", name="uq_entity_links_record"),
    )

    link_id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    provider: Mapped[str] = mapped_column(String(32), index=True)
    record_id: Mapped[str] = mapped_column(String(128), index=True)
    person_id: Mapped[str] = mapped_column(String(64), index=True)
    match_method: Mapped[str] = mapped_column(String(64))
    match_score: Mapped[float] = mapped_column(Float, default=1.0)
    match_explanation_json: Mapped[str] = mapped_column(Text, default="{}")
    is_active: Mapped[bool] = mapped_column(Boolean, default=True, index=True)
    linked_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow)
    run_id: Mapped[str] = mapped_column(String(64))


class MergeEvent(Base):
    """Reversible merge/split audit log storing exact prior record->person snapshots."""

    __tablename__ = "merge_events"

    merge_id: Mapped[str] = mapped_column(String(64), primary_key=True)
    event_type: Mapped[str] = mapped_column(String(32))  # merge | split | unmerge
    source_person_id: Mapped[str] = mapped_column(String(64), index=True)
    target_person_id: Mapped[str] = mapped_column(String(64), index=True)
    affected_record_keys_json: Mapped[str] = mapped_column(Text)
    prev_links_snapshot_json: Mapped[str] = mapped_column(Text)
    reason: Mapped[str] = mapped_column(Text)
    score: Mapped[float | None] = mapped_column(Float, nullable=True)
    actor: Mapped[str] = mapped_column(String(128))
    is_reverted: Mapped[bool] = mapped_column(Boolean, default=False, index=True)
    reverted_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow)


class CorrectionProposal(Base):
    """Agent-submitted correction proposals requiring human approval before mutating entities."""

    __tablename__ = "correction_proposals"

    proposal_id: Mapped[str] = mapped_column(String(64), primary_key=True)
    person_id: Mapped[str] = mapped_column(String(64), index=True)
    field_name: Mapped[str] = mapped_column(String(32))
    current_value_json: Mapped[str] = mapped_column(Text)
    proposed_value_json: Mapped[str] = mapped_column(Text)
    evidence_quote: Mapped[str] = mapped_column(Text)
    source_provider: Mapped[str | None] = mapped_column(String(32), nullable=True)
    source_record_id: Mapped[str | None] = mapped_column(String(128), nullable=True)
    caller_id: Mapped[str] = mapped_column(String(128))
    status: Mapped[str] = mapped_column(String(32), default="pending_approval", index=True)
    reviewer_id: Mapped[str | None] = mapped_column(String(128), nullable=True)
    reviewer_note: Mapped[str | None] = mapped_column(Text, nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow)
    decided_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)


class CandidateEmbedding(Base):
    """Vector & lexical search document backing hybrid RRF search."""

    __tablename__ = "candidate_embeddings"

    person_id: Mapped[str] = mapped_column(String(64), primary_key=True)
    search_text: Mapped[str] = mapped_column(Text)
    embedding_blob: Mapped[bytes] = mapped_column(LargeBinary)
    embedding_dim: Mapped[int] = mapped_column(Integer)
    embedding_model: Mapped[str] = mapped_column(String(128))
    content_hash: Mapped[str] = mapped_column(String(64))
    updated_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow)


class AuditLog(Base):
    """PII-redacted audit trail for agent actions, merges, reviews, and approvals."""

    __tablename__ = "audit_logs"

    audit_id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    actor: Mapped[str] = mapped_column(String(128))
    role: Mapped[str] = mapped_column(String(64))
    action: Mapped[str] = mapped_column(String(64), index=True)
    target_id: Mapped[str | None] = mapped_column(String(128), nullable=True)
    details_json: Mapped[str] = mapped_column(Text, default="{}")
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow)
