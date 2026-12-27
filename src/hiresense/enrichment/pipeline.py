"""Enrichment pipeline: baseline vs improved cost optimizations, selective reprocessing, and human review persistence."""

from __future__ import annotations

import hashlib
import json
import logging
import time
import uuid
from dataclasses import dataclass, field
from datetime import UTC, datetime
from typing import Any

from sqlalchemy import and_, select
from sqlalchemy.orm import Session

from hiresense.config import Settings
from hiresense.enrichment.budget import BudgetExceededError, BudgetTracker
from hiresense.enrichment.context_pruner import prune_context
from hiresense.enrichment.llm_client import OpenAICompatLLMClient, offline_extract
from hiresense.enrichment.prompts import (
    DEFAULT_FIELD_PROMPT_VERSIONS_BASELINE,
    DEFAULT_FIELD_PROMPT_VERSIONS_IMPROVED,
    build_baseline_messages,
    build_batch_messages,
    build_retry_feedback_messages,
    render_record_for_llm,
)
from hiresense.enrichment.validator import ValidationResult, validate_and_ground
from hiresense.safety.injection import detect_prompt_injection
from hiresense.schemas import ENRICHED_FIELD_NAMES, EnrichedFieldValue, LLMExtractionPayload
from hiresense.storage.db import DatabaseManager
from hiresense.storage.models import EnrichedField, ReviewQueueItem, SourceRecord

logger = logging.getLogger("hiresense.enrichment")


@dataclass
class EnrichmentTarget:
    provider: str
    record_id: str
    redacted_payload: dict[str, Any]
    raw_text: str
    pruned_text: str
    input_hash: str
    injection_suspected: bool
    route_tier: str  # "small" | "large"


@dataclass
class EnrichmentRunStats:
    run_id: str
    mode: str
    backend: str
    total_candidates: int = 0
    processed_records: int = 0
    cache_hits: int = 0
    skipped_unchanged: int = 0
    human_overrides_preserved: int = 0
    llm_calls: int = 0
    small_model_records: int = 0
    large_model_records: int = 0
    retries_executed: int = 0
    escalations_to_large: int = 0
    review_items_created: int = 0
    budget_halted: bool = False
    wall_seconds: float = 0.0
    prompt_tokens: int = 0
    cached_prompt_tokens: int = 0
    completion_tokens: int = 0
    estimated_cost_usd: float = 0.0
    throughput_rps: float = 0.0
    errors: int = 0
    details: dict[str, Any] = field(default_factory=dict)


def _compute_input_hash(raw_text: str) -> str:
    return hashlib.sha256(raw_text.encode("utf-8")).hexdigest()[:32]


def _choose_route_tier(provider: str, payload: dict[str, Any], injection_suspected: bool) -> str:
    """Route clean structured records to the small model; complex/risky ones to large model."""
    if injection_suspected or provider == "provider_c":
        return "large"
    if provider == "provider_a":
        filled = sum(
            1 for k in ("full_name", "location", "current_company", "current_title", "skills")
            if payload.get(k)
        )
        return "small" if filled >= 3 else "large"
    if provider == "provider_b":
        filled = sum(1 for k in ("name", "city", "employer", "designation") if payload.get(k))
        resume_len = len(str(payload.get("resume_text") or ""))
        return "small" if (filled >= 3 and resume_len <= 550) else "large"
    return "large"


def select_enrichment_targets(
    db: DatabaseManager,
    *,
    min_records: int = 550,
    specific_keys: list[tuple[str, str]] | None = None,
    include_all_provider_c: bool = True,
) -> list[EnrichmentTarget]:
    """Select active records to enrich: ALWAYS includes all Provider C + injections + balanced A/B."""
    with db.session() as session:
        if specific_keys is not None:
            rows: list[SourceRecord] = []
            for prov, rid in specific_keys:
                r = session.get(SourceRecord, (prov, rid))
                if r is not None and not r.is_deleted:
                    rows.append(r)
        else:
            pc_rows = list(
                session.scalars(
                    select(SourceRecord)
                    .where(SourceRecord.provider == "provider_c", SourceRecord.is_deleted.is_(False))
                    .order_by(SourceRecord.record_id)
                )
            ) if include_all_provider_c else []

            inj_rows = list(
                session.scalars(
                    select(SourceRecord)
                    .where(
                        SourceRecord.provider != "provider_c",
                        SourceRecord.is_deleted.is_(False),
                        SourceRecord.injection_suspected.is_(True),
                    )
                    .order_by(SourceRecord.provider, SourceRecord.record_id)
                )
            )
            remaining = max(0, min_records - len(pc_rows) - len(inj_rows))
            half_a = remaining // 2
            half_b = remaining - half_a
            pa_rows = list(
                session.scalars(
                    select(SourceRecord)
                    .where(
                        SourceRecord.provider == "provider_a",
                        SourceRecord.is_deleted.is_(False),
                        SourceRecord.injection_suspected.is_(False),
                    )
                    .order_by(SourceRecord.record_id)
                    .limit(half_a)
                )
            )
            pb_rows = list(
                session.scalars(
                    select(SourceRecord)
                    .where(
                        SourceRecord.provider == "provider_b",
                        SourceRecord.is_deleted.is_(False),
                        SourceRecord.injection_suspected.is_(False),
                    )
                    .order_by(SourceRecord.record_id)
                    .limit(half_b)
                )
            )
            rows = pc_rows + inj_rows + pa_rows + pb_rows

        targets: list[EnrichmentTarget] = []
        seen: set[tuple[str, str]] = set()
        for r in rows:
            key = (r.provider, r.record_id)
            if key in seen:
                continue
            seen.add(key)
            payload = json.loads(r.redacted_payload_json)
            raw_text = render_record_for_llm(r.provider, payload)
            pruned = prune_context(raw_text, max_chars=600)
            inj = r.injection_suspected or detect_prompt_injection(raw_text).suspected
            targets.append(
                EnrichmentTarget(
                    provider=r.provider,
                    record_id=r.record_id,
                    redacted_payload=payload,
                    raw_text=raw_text,
                    pruned_text=pruned,
                    input_hash=_compute_input_hash(raw_text),
                    injection_suspected=inj,
                    route_tier=_choose_route_tier(r.provider, payload, inj),
                )
            )
        return targets


def _find_fields_needing_work(
    session: Session,
    target: EnrichmentTarget,
    desired_model: str,
    field_prompt_versions: dict[str, str],
    *,
    force_reprocess: bool = False,
) -> tuple[list[str], int]:
    """Return (field_names requiring recomputation, count of preserved human overrides)."""
    current_rows = list(
        session.scalars(
            select(EnrichedField).where(
                and_(
                    EnrichedField.provider == target.provider,
                    EnrichedField.record_id == target.record_id,
                    EnrichedField.is_current.is_(True),
                )
            )
        )
    )
    by_field = {r.field_name: r for r in current_rows}
    needed: list[str] = []
    preserved_overrides = 0
    for fname in ENRICHED_FIELD_NAMES:
        row = by_field.get(fname)
        if row is not None and row.origin == "human_override":
            # Reviewer decision ALWAYS survives reprocessing!
            preserved_overrides += 1
            continue
        if (
            not force_reprocess
            and row is not None
            and row.input_hash == target.input_hash
            and row.model == desired_model
            and row.prompt_version == field_prompt_versions[fname]
        ):
            continue
        needed.append(fname)
    return needed, preserved_overrides


def _persist_validation_result(
    session: Session,
    target: EnrichmentTarget,
    val_result: ValidationResult,
    fields_to_write: set[str],
    *,
    origin: str = "llm",
    confidence_threshold: float = 0.72,
) -> int:
    """Persist updated fields (never overwriting human_override) and enqueue review items."""
    review_created = 0
    for fname in fields_to_write:
        ef: EnrichedFieldValue = val_result.fields[fname]
        existing = session.scalar(
            select(EnrichedField).where(
                and_(
                    EnrichedField.provider == target.provider,
                    EnrichedField.record_id == target.record_id,
                    EnrichedField.field_name == fname,
                    EnrichedField.is_current.is_(True),
                )
            )
        )
        if existing is not None:
            if existing.origin == "human_override":
                continue
            existing.is_current = False
        session.add(
            EnrichedField(
                provider=target.provider,
                record_id=target.record_id,
                field_name=fname,
                field_value_json=json.dumps(ef.value, ensure_ascii=False),
                source_text_quote=ef.source_text,
                confidence=ef.confidence,
                ground_verified=bool(ef.source_text) if ef.value not in (None, [], "unknown", "") else True,
                model=ef.model,
                prompt_version=ef.prompt_version,
                input_hash=target.input_hash,
                origin=origin,
                is_current=True,
            )
        )

    # Enqueue unique pending review items (skip duplicates if already pending or decided)
    seen_reasons: set[tuple[str, str]] = set()
    for fname, reason in val_result.review_reasons:
        if fname not in fields_to_write or (fname, reason) in seen_reasons:
            continue
        seen_reasons.add((fname, reason))
        existing_review = session.scalar(
            select(ReviewQueueItem).where(
                and_(
                    ReviewQueueItem.provider == target.provider,
                    ReviewQueueItem.record_id == target.record_id,
                    ReviewQueueItem.field_name == fname,
                    ReviewQueueItem.applies_to_input_hash == target.input_hash,
                )
            )
        )
        if existing_review is not None:
            continue
        ef = val_result.fields[fname]
        # Skip noise on purely missing fields unless injection suspected
        if (
            reason == "low_confidence"
            and ef.value in (None, [], "unknown")
            and fname != "seniority"
        ):
            continue
        session.add(
            ReviewQueueItem(
                review_id=f"rev-{uuid.uuid4().hex[:12]}",
                provider=target.provider,
                record_id=target.record_id,
                field_name=fname,
                proposed_value_json=json.dumps(ef.value, ensure_ascii=False),
                source_text_quote=ef.source_text,
                confidence=ef.confidence,
                reason=reason,
                status="pending",
                applies_to_input_hash=target.input_hash,
            )
        )
        review_created += 1
    return review_created


def _parse_single_payload(raw_json: dict[str, Any], record_id: str) -> LLMExtractionPayload:
    if "items" in raw_json and isinstance(raw_json["items"], list) and raw_json["items"]:
        for item in raw_json["items"]:
            if isinstance(item, dict) and str(item.get("record_id")) == record_id:
                return LLMExtractionPayload.model_validate(item)
        if isinstance(raw_json["items"][0], dict):
            return LLMExtractionPayload.model_validate(raw_json["items"][0])
    return LLMExtractionPayload.model_validate(raw_json)


def _parse_batch_payloads(raw_json: dict[str, Any], targets: list[EnrichmentTarget]) -> dict[str, LLMExtractionPayload]:
    out: dict[str, LLMExtractionPayload] = {}
    items = raw_json.get("items")
    if isinstance(items, list):
        by_id: dict[str, dict[str, Any]] = {}
        for item in items:
            if isinstance(item, dict) and item.get("record_id") is not None:
                by_id[str(item["record_id"])] = item
        for idx, t in enumerate(targets):
            cand = by_id.get(t.record_id)
            if cand is None and idx < len(items) and isinstance(items[idx], dict) and len(items) == len(targets):
                cand = items[idx]
            if cand is not None:
                try:
                    out[t.record_id] = LLMExtractionPayload.model_validate(cand)
                except Exception:
                    continue
    elif len(targets) == 1:
        out[targets[0].record_id] = LLMExtractionPayload.model_validate(raw_json)
    return out


def _resolve_backend(settings: Settings, client: OpenAICompatLLMClient | None) -> str:
    if settings.llm_mode == "offline":
        return "offline-deterministic"
    if settings.llm_mode == "openai":
        return "openai-compatible"
    if client is not None and client.is_reachable():
        return "openai-compatible"
    logger.warning(
        "LLM endpoint %s unreachable; falling back to clearly-labeled offline-deterministic extractor",
        settings.llm_base_url,
    )
    return "offline-deterministic"


def enrich_records(
    db: DatabaseManager,
    settings: Settings,
    targets: list[EnrichmentTarget],
    *,
    mode: str = "improved",
    field_prompt_versions: dict[str, str] | None = None,
    force_reprocess: bool = False,
    persist: bool = True,
    max_budget_usd: float | None = None,
    llm_client: OpenAICompatLLMClient | None = None,
    budget_tracker: BudgetTracker | None = None,
) -> tuple[EnrichmentRunStats, dict[tuple[str, str], ValidationResult]]:
    """Run candidate enrichment in `baseline` or `improved` mode with full traceability."""
    t_start = time.perf_counter()
    run_id = f"enr-{mode}-{datetime.now(UTC).strftime('%Y%m%d%H%M%S')}-{uuid.uuid4().hex[:6]}"
    budget = budget_tracker or BudgetTracker(settings, run_id=run_id, db=db if persist else None, max_budget_usd=max_budget_usd)
    client = llm_client or (OpenAICompatLLMClient(settings, budget) if settings.llm_mode != "offline" else None)
    backend = _resolve_backend(settings, client)

    if field_prompt_versions is None:
        versions = dict(
            DEFAULT_FIELD_PROMPT_VERSIONS_BASELINE if mode == "baseline" else DEFAULT_FIELD_PROMPT_VERSIONS_IMPROVED
        )
    else:
        versions = dict(field_prompt_versions)

    stats = EnrichmentRunStats(
        run_id=run_id,
        mode=mode,
        backend=backend,
        total_candidates=len(targets),
    )
    results_map: dict[tuple[str, str], ValidationResult] = {}

    # 1) Determine per-record work plan (selective reprocessing + human override preservation)
    work_items: list[tuple[EnrichmentTarget, str, list[str]]] = []
    if persist:
        with db.session() as session:
            for t in targets:
                desired_model = (
                    "offline-deterministic"
                    if backend == "offline-deterministic"
                    else (
                        settings.llm_model
                        if mode == "baseline" or t.route_tier == "large"
                        else settings.llm_small_model
                    )
                )
                needed_fields, preserved = _find_fields_needing_work(
                    session, t, desired_model, versions, force_reprocess=force_reprocess
                )
                stats.human_overrides_preserved += preserved
                if not needed_fields:
                    stats.skipped_unchanged += 1
                    continue
                work_items.append((t, desired_model, needed_fields))
    else:
        for t in targets:
            desired_model = (
                "offline-deterministic"
                if backend == "offline-deterministic"
                else (
                    settings.llm_model
                    if mode == "baseline" or t.route_tier == "large"
                    else settings.llm_small_model
                )
            )
            work_items.append((t, desired_model, list(ENRICHED_FIELD_NAMES)))

    # 2) Execute offline-deterministic fallback cleanly if requested/unreachable
    if backend == "offline-deterministic":
        for t, desired_model, needed_fields in work_items:
            raw_payload = offline_extract(t.provider, t.redacted_payload, t.raw_text)
            vr = validate_and_ground(
                raw_payload,
                t.raw_text,
                model=desired_model,
                field_prompt_versions=versions,
                confidence_threshold=settings.llm_review_confidence_threshold,
            )
            results_map[(t.provider, t.record_id)] = vr
            stats.processed_records += 1
            if persist:
                with db.session() as session:
                    stats.review_items_created += _persist_validation_result(
                        session, t, vr, set(needed_fields), origin="fallback",
                        confidence_threshold=settings.llm_review_confidence_threshold,
                    )
        stats.wall_seconds = round(time.perf_counter() - t_start, 4)
        stats.throughput_rps = round(stats.processed_records / max(stats.wall_seconds, 1e-6), 2)
        return stats, results_map

    assert client is not None

    # Local content-addressed cache for improved mode (avoids duplicate calls for identical texts in same run)
    local_cache: dict[tuple[str, str, str], LLMExtractionPayload] = {}
    prompt_ver_tag = ",".join(sorted(set(versions.values())))

    # 3) BASELINE: single-record, verbose prompt, unpruned context, large model always
    if mode == "baseline":
        for idx_b, (t, desired_model, needed_fields) in enumerate(work_items, start=1):
            if idx_b % 10 == 0 or idx_b == 1:
                logger.info("Baseline progress %d/%d (model=%s)", idx_b, len(work_items), desired_model)
            try:
                outcome = client.complete_json(
                    messages=build_baseline_messages(t.record_id, t.raw_text),
                    model=desired_model,
                    prompt_version=prompt_ver_tag,
                    mode="baseline",
                    batch_size=1,
                    max_tokens=1100,
                )
                stats.llm_calls += 1
                stats.large_model_records += 1
                raw_payload = _parse_single_payload(outcome.raw_json, t.record_id)
                vr = validate_and_ground(
                    raw_payload,
                    t.raw_text,
                    model=desired_model,
                    field_prompt_versions=versions,
                    confidence_threshold=settings.llm_review_confidence_threshold,
                )
                results_map[(t.provider, t.record_id)] = vr
                stats.processed_records += 1
                if persist:
                    with db.session() as session:
                        stats.review_items_created += _persist_validation_result(
                            session, t, vr, set(needed_fields), origin="llm",
                            confidence_threshold=settings.llm_review_confidence_threshold,
                        )
            except BudgetExceededError:
                logger.warning("Baseline run halted by spending budget cap at $%.6f", budget.spent_usd)
                stats.budget_halted = True
                break
            except Exception as exc:
                logger.warning("Baseline enrichment failed for %s:%s: %s", t.provider, t.record_id, exc)
                stats.errors += 1
    else:
        # 4) IMPROVED: batching + prefix-stable prompt + context pruning + model routing + cache + escalation
        # Process small-tier queue FIRST, collecting escalations so GPU servers (Ollama/vLLM) swap models only ONCE!
        small_queue = [(t, m, nf) for (t, m, nf) in work_items if m == settings.llm_small_model]
        large_queue = [(t, m, nf) for (t, m, nf) in work_items if m != settings.llm_small_model]
        deferred_escalations: list[tuple[EnrichmentTarget, list[str], list[str]]] = []

        for tier_idx, (tier_model, queue) in enumerate(((settings.llm_small_model, small_queue), (settings.llm_model, large_queue))):
            batch_size = settings.llm_batch_size
            uncached_queue: list[tuple[EnrichmentTarget, str, list[str]]] = []

            # Memoization cache check
            for item in queue:
                t, m, nf = item
                ck = (t.input_hash, m, prompt_ver_tag)
                if ck in local_cache:
                    stats.cache_hits += 1
                    vr = validate_and_ground(
                        local_cache[ck],
                        t.raw_text,
                        model=m,
                        field_prompt_versions=versions,
                        confidence_threshold=settings.llm_review_confidence_threshold,
                    )
                    results_map[(t.provider, t.record_id)] = vr
                    stats.processed_records += 1
                    if persist:
                        with db.session() as session:
                            stats.review_items_created += _persist_validation_result(
                                session, t, vr, set(nf), origin="llm",
                                confidence_threshold=settings.llm_review_confidence_threshold,
                            )
                else:
                    uncached_queue.append(item)

            for i in range(0, len(uncached_queue), batch_size):
                if stats.budget_halted:
                    break
                chunk = uncached_queue[i : i + batch_size]
                batch_inputs = [(t.record_id, t.pruned_text) for (t, _, _) in chunk]
                try:
                    logger.info(
                        "Enriching %s batch %d-%d/%d (model=%s)",
                        tier_model, i + 1, min(i + batch_size, len(uncached_queue)), len(uncached_queue), tier_model,
                    )
                    outcome = client.complete_json(
                        messages=build_batch_messages(batch_inputs),
                        model=tier_model,
                        prompt_version=prompt_ver_tag,
                        mode="improved",
                        batch_size=len(chunk),
                        max_tokens=550 * len(chunk) + 250,
                    )
                    stats.llm_calls += 1
                    parsed_map = _parse_batch_payloads(outcome.raw_json, [c[0] for c in chunk])
                except BudgetExceededError:
                    logger.warning("Improved run halted by spending budget cap at $%.6f", budget.spent_usd)
                    stats.budget_halted = True
                    break
                except Exception as exc:
                    logger.warning("Batch LLM call failed (%s); queuing per-record retries", exc)
                    parsed_map = {}
                    stats.errors += 1

                for t, m, nf in chunk:
                    if m == settings.llm_small_model:
                        stats.small_model_records += 1
                    else:
                        stats.large_model_records += 1

                    raw_payload = parsed_map.get(t.record_id)
                    if raw_payload is None:
                        if tier_idx == 0 and settings.llm_small_model != settings.llm_model:
                            deferred_escalations.append((t, nf, ["missing record in batch output"]))
                            continue
                        try:
                            stats.retries_executed += 1
                            ro = client.complete_json(
                                messages=build_retry_feedback_messages(
                                    t.record_id, t.raw_text, ["missing record in batch output"]
                                ),
                                model=settings.llm_model,
                                prompt_version=prompt_ver_tag,
                                mode="retry",
                                batch_size=1,
                                max_tokens=900,
                            )
                            stats.llm_calls += 1
                            raw_payload = _parse_single_payload(ro.raw_json, t.record_id)
                        except BudgetExceededError:
                            stats.budget_halted = True
                            break
                        except Exception:
                            stats.errors += 1
                            continue

                    vr = validate_and_ground(
                        raw_payload,
                        t.raw_text,
                        model=m,
                        field_prompt_versions=versions,
                        confidence_threshold=settings.llm_review_confidence_threshold,
                    )

                    # Defer small->large escalations until large tier runs (avoids GPU VRAM thrashing!)
                    if vr.needs_retry and not stats.budget_halted:
                        if tier_idx == 0 and settings.llm_small_model != settings.llm_model:
                            deferred_escalations.append((t, nf, vr.issues))
                            results_map[(t.provider, t.record_id)] = vr  # fallback if escalation budget-halts
                            continue
                        try:
                            stats.retries_executed += 1
                            ro = client.complete_json(
                                messages=build_retry_feedback_messages(t.record_id, t.raw_text, vr.issues),
                                model=settings.llm_model,
                                prompt_version=prompt_ver_tag,
                                mode="retry",
                                batch_size=1,
                                max_tokens=900,
                            )
                            stats.llm_calls += 1
                            retry_payload = _parse_single_payload(ro.raw_json, t.record_id)
                            vr_retry = validate_and_ground(
                                retry_payload,
                                t.raw_text,
                                model=settings.llm_model,
                                field_prompt_versions=versions,
                                confidence_threshold=settings.llm_review_confidence_threshold,
                            )
                            if len(vr_retry.issues) <= len(vr.issues):
                                vr = vr_retry
                                raw_payload = retry_payload
                        except BudgetExceededError:
                            stats.budget_halted = True
                        except Exception:
                            stats.errors += 1

                    local_cache[(t.input_hash, m, prompt_ver_tag)] = raw_payload
                    results_map[(t.provider, t.record_id)] = vr
                    stats.processed_records += 1
                    if persist:
                        with db.session() as session:
                            stats.review_items_created += _persist_validation_result(
                                session, t, vr, set(nf), origin="llm",
                                confidence_threshold=settings.llm_review_confidence_threshold,
                            )

        # Drain deferred small->large escalations together on llm_model (single VRAM residency!)
        if deferred_escalations and not stats.budget_halted:
            logger.info("Draining %d escalated records on large model %s", len(deferred_escalations), settings.llm_model)
            for t, nf, issues in deferred_escalations:
                if stats.budget_halted:
                    break
                try:
                    stats.retries_executed += 1
                    stats.escalations_to_large += 1
                    ro = client.complete_json(
                        messages=build_retry_feedback_messages(t.record_id, t.raw_text, issues),
                        model=settings.llm_model,
                        prompt_version=prompt_ver_tag,
                        mode="retry",
                        batch_size=1,
                        max_tokens=900,
                    )
                    stats.llm_calls += 1
                    esc_payload = _parse_single_payload(ro.raw_json, t.record_id)
                    vr = validate_and_ground(
                        esc_payload,
                        t.raw_text,
                        model=settings.llm_model,
                        field_prompt_versions=versions,
                        confidence_threshold=settings.llm_review_confidence_threshold,
                    )
                    prev = results_map.get((t.provider, t.record_id))
                    if prev is None or len(vr.issues) <= len(prev.issues):
                        results_map[(t.provider, t.record_id)] = vr
                    final_vr = results_map[(t.provider, t.record_id)]
                    stats.processed_records += 1
                    if persist:
                        with db.session() as session:
                            stats.review_items_created += _persist_validation_result(
                                session, t, final_vr, set(nf), origin="llm",
                                confidence_threshold=settings.llm_review_confidence_threshold,
                            )
                except BudgetExceededError:
                    stats.budget_halted = True
                except Exception:
                    stats.errors += 1
                    prev = results_map.get((t.provider, t.record_id))
                    if prev is not None and persist:
                        stats.processed_records += 1
                        with db.session() as session:
                            stats.review_items_created += _persist_validation_result(
                                session, t, prev, set(nf), origin="llm",
                                confidence_threshold=settings.llm_review_confidence_threshold,
                            )

    bsum = budget.summary()
    stats.prompt_tokens = int(bsum["prompt_tokens"])
    stats.cached_prompt_tokens = int(bsum["cached_prompt_tokens"])
    stats.completion_tokens = int(bsum["completion_tokens"])
    stats.estimated_cost_usd = float(bsum["estimated_cost_usd"])
    stats.wall_seconds = round(time.perf_counter() - t_start, 4)
    stats.throughput_rps = round(stats.processed_records / max(stats.wall_seconds, 1e-6), 2)
    return stats, results_map
