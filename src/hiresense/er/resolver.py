"""Golden record assembly, entity resolution execution, and transactional merge/unmerge/split."""

from __future__ import annotations

import hashlib
import json
import uuid
from collections import defaultdict
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from sqlalchemy import select
from sqlalchemy.orm import Session

from hiresense.er.blocking import ERRecord, generate_candidate_pairs
from hiresense.er.clustering import cluster_scored_pairs
from hiresense.er.features import PairFeatureExtractor
from hiresense.er.matchers import LogisticERMatcher, PairMatcher
from hiresense.er.normalizers import (
    canonical_skill_set,
    email_local_part,
    normalize_city,
    normalize_company,
    normalize_email,
    normalize_phone,
    normalize_title,
    parse_name_parts,
)
from hiresense.storage.db import DatabaseManager
from hiresense.storage.models import (
    AuditLog,
    EnrichedField,
    EntityLink,
    MergeEvent,
    PersonEntity,
    RecordContact,
    SourceRecord,
)

# Tie-break provider trust ordering when updated_at dates are equal
PROVIDER_PRIORITY: dict[str, int] = {
    "provider_b": 3,  # structured + resume text
    "provider_a": 2,  # structured JSONL
    "provider_c": 1,  # free-text referral notes
}


@dataclass
class ResolutionStats:
    run_id: str
    active_records: int
    candidate_pairs: int
    clusters_created: int
    multi_record_people: int
    matcher_name: str
    threshold: float


def _load_er_records(session: Session) -> tuple[list[ERRecord], dict[tuple[str, str], dict[str, Any]]]:
    """Load all active (non-deleted) records using isolated contacts ONLY in-memory for ER blocking."""
    src_rows = list(
        session.scalars(
            select(SourceRecord)
            .where(SourceRecord.is_deleted.is_(False))
            .order_by(SourceRecord.provider, SourceRecord.record_id)
        )
    )
    contacts = {
        (c.provider, c.record_id): c
        for c in session.scalars(select(RecordContact))
    }
    enriched_map: dict[tuple[str, str], dict[str, EnrichedField]] = defaultdict(dict)
    for ef in session.scalars(select(EnrichedField).where(EnrichedField.is_current.is_(True))):
        enriched_map[(ef.provider, ef.record_id)][ef.field_name] = ef

    er_records: list[ERRecord] = []
    raw_fields_lookup: dict[tuple[str, str], dict[str, Any]] = {}

    for idx, sr in enumerate(src_rows):
        key = (sr.provider, sr.record_id)
        payload = json.loads(sr.redacted_payload_json)
        ef_map = enriched_map.get(key, {})
        contact = contacts.get(key)

        def _ef_val(fname: str, _ef: dict[str, EnrichedField] = ef_map) -> Any:
            row = _ef.get(fname)
            if row is None:
                return None
            return json.loads(row.field_value_json)

        def _prefer_enriched(fname: str, fallback: Any, _ef: dict[str, EnrichedField] = ef_map) -> Any:
            row = _ef.get(fname)
            if row is not None and row.origin == "human_override":
                return json.loads(row.field_value_json)
            ev = _ef_val(fname, _ef)
            if ev not in (None, "", [], "unknown"):
                return ev
            return fallback

        if sr.provider == "provider_a":
            name_raw = _prefer_enriched("name", payload.get("full_name"))
            city_raw = _prefer_enriched("city", payload.get("location"))
            comp_raw = _prefer_enriched("company", payload.get("current_company"))
            title_raw = _prefer_enriched("title", payload.get("current_title"))
            skills_raw = _prefer_enriched("skills", payload.get("skills") or [])
        elif sr.provider == "provider_b":
            name_raw = _prefer_enriched("name", payload.get("name"))
            city_raw = _prefer_enriched("city", payload.get("city"))
            comp_raw = _prefer_enriched("company", payload.get("employer"))
            title_raw = _prefer_enriched("title", payload.get("designation"))
            skills_raw = _prefer_enriched("skills", [])
        else:
            name_raw = _ef_val("name")
            city_raw = _ef_val("city")
            comp_raw = _ef_val("company")
            title_raw = _ef_val("title")
            skills_raw = _ef_val("skills") or []

        years_raw = _ef_val("years_experience")
        sen_raw = _ef_val("seniority")

        full_norm, first_c, last_n, first_init = parse_name_parts(name_raw)
        email_n = normalize_email(contact.email if contact else None)
        phone_n = normalize_phone(contact.phone if contact else None)
        city_n = normalize_city(city_raw)
        comp_n = normalize_company(comp_raw)
        title_n, title_sen = normalize_title(title_raw)
        seniority = sen_raw if sen_raw not in (None, "", "unknown") else title_sen
        skills_list = skills_raw if isinstance(skills_raw, list) else []

        block_text = " ".join(
            x for x in (full_norm, city_n or "", comp_n or "", title_n or "", " ".join(skills_list[:4])) if x
        ).strip().lower()

        er_records.append(
            ERRecord(
                idx=idx,
                provider=sr.provider,
                record_id=sr.record_id,
                name_raw=str(name_raw) if name_raw else None,
                name_full_norm=full_norm,
                first_canon=first_c,
                last_norm=last_n,
                first_is_initial=first_init,
                email_norm=email_n,
                email_local=email_local_part(email_n),
                phone_norm=phone_n,
                city_norm=city_n,
                company_norm=comp_n,
                title_norm=title_n,
                seniority=str(seniority or "unknown"),
                skills_norm=canonical_skill_set(skills_list),
                years_exp=float(years_raw) if years_raw is not None else None,
                updated_at=sr.source_updated_at,
                text_for_blocking=block_text,
            )
        )
        raw_fields_lookup[key] = {
            "name": name_raw,
            "city": city_n,
            "company": comp_n,
            "title": title_n,
            "seniority": seniority or "unknown",
            "skills": skills_list,
            "years_experience": years_raw,
            "updated_at": sr.source_updated_at,
            "injection_suspected": sr.injection_suspected,
            "enriched_rows": ef_map,
        }
    return er_records, raw_fields_lookup


def _stable_person_id(member_keys: list[tuple[str, str]]) -> str:
    """Generate deterministic person_id from sorted anchor record keys."""
    anchor = "|".join(f"{p}:{r}" for p, r in sorted(member_keys))
    return f"PER-{hashlib.sha256(anchor.encode('utf-8')).hexdigest()[:10].upper()}"


def _build_golden_profile_for_keys(
    session: Session,
    person_id: str,
    keys: list[tuple[str, str]],
    raw_lookup: dict[tuple[str, str], dict[str, Any]] | None = None,
) -> PersonEntity | None:
    """Assemble golden record selecting human_override > newest source_updated_at > provider trust."""
    if not keys:
        return None
    if raw_lookup is None:
        _, raw_lookup = _load_er_records(session)

    valid_keys = [k for k in keys if k in raw_lookup]
    if not valid_keys:
        pe = session.get(PersonEntity, person_id)
        if pe is not None:
            pe.is_active = False
            pe.updated_at = datetime.now(UTC)
        return pe

    def _sort_key(k: tuple[str, str]) -> tuple[str, int, str]:
        info = raw_lookup[k]
        return (str(info.get("updated_at") or "0000-00-00"), PROVIDER_PRIORITY.get(k[0], 0), k[1])

    ordered_keys = sorted(valid_keys, key=_sort_key, reverse=True)
    provenance: dict[str, Any] = {}
    chosen: dict[str, Any] = {}

    for fname in ("name", "city", "company", "title", "seniority", "years_experience"):
        # First check any human_override across linked records!
        best_key: tuple[str, str] | None = None
        best_val: Any = None
        best_meta: dict[str, Any] = {}

        for k in ordered_keys:
            ef_row = raw_lookup[k]["enriched_rows"].get(fname)
            if ef_row is not None and ef_row.origin == "human_override":
                val = json.loads(ef_row.field_value_json)
                if val not in (None, "", "unknown"):
                    best_key = k
                    best_val = val
                    best_meta = {
                        "provider": k[0],
                        "record_id": k[1],
                        "source_updated_at": raw_lookup[k]["updated_at"],
                        "source_text": ef_row.source_text_quote,
                        "confidence": ef_row.confidence,
                        "model": ef_row.model,
                        "prompt_version": ef_row.prompt_version,
                        "origin": ef_row.origin,
                    }
                    break

        if best_key is None:
            for k in ordered_keys:
                info = raw_lookup[k]
                val = info.get(fname)
                if val in (None, "", "unknown"):
                    continue
                # Prefer non-initial full name when picking canonical_name
                if fname == "name" and best_val is not None:
                    _, _, _, cur_init = parse_name_parts(str(val))
                    if cur_init:
                        continue
                ef_row = info["enriched_rows"].get(fname)
                best_key = k
                best_val = val
                best_meta = {
                    "provider": k[0],
                    "record_id": k[1],
                    "source_updated_at": info["updated_at"],
                    "source_text": ef_row.source_text_quote if ef_row else str(val),
                    "confidence": ef_row.confidence if ef_row else 0.85,
                    "model": ef_row.model if ef_row else "source_structured",
                    "prompt_version": ef_row.prompt_version if ef_row else "raw",
                    "origin": ef_row.origin if ef_row else "source",
                }
                if fname != "name":
                    break
                _, _, _, is_init = parse_name_parts(str(val))
                if not is_init:
                    break

        chosen[fname] = best_val if best_val is not None else ("unknown" if fname == "seniority" else None)
        if best_key is not None:
            # Record conflicting values from other providers for full audit transparency!
            conflicts = []
            for ok in ordered_keys:
                if ok == best_key:
                    continue
                ov = raw_lookup[ok].get(fname)
                if ov not in (None, "", "unknown") and str(ov).lower() != str(best_val).lower():
                    conflicts.append({
                        "provider": ok[0],
                        "record_id": ok[1],
                        "value": ov,
                        "source_updated_at": raw_lookup[ok]["updated_at"],
                    })
            if conflicts:
                best_meta["conflicting_sources"] = conflicts
            provenance[fname] = best_meta

    # Union skills preserving original casing + per-source trace
    skills_union: list[str] = []
    seen_sk: set[str] = set()
    skills_sources: list[dict[str, Any]] = []
    for k in ordered_keys:
        info = raw_lookup[k]
        sk_list = info.get("skills") or []
        if sk_list:
            added = []
            for sk in sk_list:
                sk_s = str(sk).strip()
                if sk_s and sk_s.lower() not in seen_sk:
                    seen_sk.add(sk_s.lower())
                    skills_union.append(sk_s)
                    added.append(sk_s)
            if added:
                ef_row = info["enriched_rows"].get("skills")
                skills_sources.append({
                    "provider": k[0],
                    "record_id": k[1],
                    "source_updated_at": info["updated_at"],
                    "added_skills": added,
                    "source_text": ef_row.source_text_quote if ef_row else ", ".join(added),
                    "model": ef_row.model if ef_row else "source_structured",
                    "prompt_version": ef_row.prompt_version if ef_row else "raw",
                    "origin": ef_row.origin if ef_row else "source",
                })
    provenance["skills"] = {"sources": skills_sources}
    any_injection = any(raw_lookup[k]["injection_suspected"] for k in ordered_keys)

    pe = session.get(PersonEntity, person_id)
    if pe is None:
        pe = PersonEntity(person_id=person_id)
        session.add(pe)
    pe.canonical_name = str(chosen["name"]) if chosen["name"] else None
    pe.canonical_city = str(chosen["city"]) if chosen["city"] else None
    pe.canonical_company = str(chosen["company"]) if chosen["company"] else None
    pe.canonical_title = str(chosen["title"]) if chosen["title"] else None
    pe.canonical_seniority = str(chosen["seniority"] or "unknown")
    pe.canonical_skills_json = json.dumps(skills_union, ensure_ascii=False)
    pe.canonical_years_experience = float(chosen["years_experience"]) if chosen["years_experience"] is not None else None
    pe.provenance_json = json.dumps(provenance, ensure_ascii=False)
    pe.injection_flagged = any_injection
    pe.is_active = True
    pe.updated_at = datetime.now(UTC)
    return pe


def resolve_and_build_golden_records(
    db: DatabaseManager,
    *,
    matcher: PairMatcher | None = None,
    model_path: Path | None = None,
    run_id: str | None = None,
) -> ResolutionStats:
    """Run full blocking -> scoring -> conflict-aware clustering -> golden profile materialization."""
    rid = run_id or f"er-{datetime.now(UTC).strftime('%Y%m%d%H%M%S')}-{uuid.uuid4().hex[:6]}"
    if matcher is None:
        if model_path is not None and model_path.exists():
            matcher = LogisticERMatcher.load_json(model_path)
        else:
            matcher = LogisticERMatcher()

    with db.session() as session:
        records, raw_lookup = _load_er_records(session)
        pairs = generate_candidate_pairs(records)
        extractor = PairFeatureExtractor(records)

        scored_edges: list[tuple[int, int, float, dict[str, Any]]] = []
        for ia, ib in pairs:
            ra, rb = records[ia], records[ib]
            feats = extractor.compute(ra, rb)
            score, expl = matcher.score_pair(feats, ra, rb)
            if score >= matcher.threshold:
                scored_edges.append((ia, ib, score, expl))

        clusters, link_info = cluster_scored_pairs(
            records, scored_edges, threshold=matcher.threshold, use_conflict_guard=True
        )

        # Deactivate stale links (e.g. from soft-deleted records) and deactivate old person rows cleanly
        active_record_keys = {(r.provider, r.record_id) for r in records}
        for existing_link in session.scalars(select(EntityLink)):
            if (existing_link.provider, existing_link.record_id) not in active_record_keys:
                existing_link.is_active = False

        # Preserve prior active person_ids where we had manual merges/splits unless recomputed
        new_person_ids: set[str] = set()
        multi_count = 0

        for cluster in clusters:
            member_keys = [(records[i].provider, records[i].record_id) for i in cluster]
            pid = _stable_person_id(member_keys)
            new_person_ids.add(pid)
            if len(cluster) > 1:
                multi_count += 1
            for i in cluster:
                r = records[i]
                score, expl = link_info[i]
                link = session.scalar(
                    select(EntityLink).where(
                        EntityLink.provider == r.provider,
                        EntityLink.record_id == r.record_id,
                    )
                )
                if link is None:
                    link = EntityLink(
                        provider=r.provider,
                        record_id=r.record_id,
                        person_id=pid,
                        match_method=matcher.name,
                        match_score=score,
                        match_explanation_json=json.dumps(expl),
                        is_active=True,
                        run_id=rid,
                    )
                    session.add(link)
                else:
                    link.person_id = pid
                    link.match_method = matcher.name
                    link.match_score = score
                    link.match_explanation_json = json.dumps(expl)
                    link.is_active = True
                    link.linked_at = datetime.now(UTC)
                    link.run_id = rid

            _build_golden_profile_for_keys(session, pid, member_keys, raw_lookup=raw_lookup)

        # Soft-deactivate orphaned person entities (e.g. after deletions or re-clustering)
        for pe in session.scalars(select(PersonEntity).where(PersonEntity.is_active.is_(True))):
            if pe.person_id not in new_person_ids:
                pe.is_active = False
                pe.updated_at = datetime.now(UTC)

        return ResolutionStats(
            run_id=rid,
            active_records=len(records),
            candidate_pairs=len(pairs),
            clusters_created=len(clusters),
            multi_record_people=multi_count,
            matcher_name=matcher.name,
            threshold=matcher.threshold,
        )


def merge_entities(
    db: DatabaseManager,
    source_person_id: str,
    target_person_id: str,
    *,
    actor: str = "system",
    reason: str = "manual_merge",
    score: float | None = None,
) -> str:
    """Transactionally merge source_person_id into target_person_id and save full reversible snapshot."""
    if source_person_id == target_person_id:
        raise ValueError("Cannot merge a person entity into itself")
    merge_id = f"mrg-{uuid.uuid4().hex[:12]}"

    with db.session() as session:
        src_links = list(
            session.scalars(
                select(EntityLink).where(
                    EntityLink.person_id == source_person_id,
                    EntityLink.is_active.is_(True),
                )
            )
        )
        if not src_links:
            raise ValueError(f"No active links found for {source_person_id}")

        tgt_links = list(
            session.scalars(
                select(EntityLink).where(
                    EntityLink.person_id == target_person_id,
                    EntityLink.is_active.is_(True),
                )
            )
        )
        if not tgt_links:
            raise ValueError(f"No active links found for {target_person_id}")

        snapshot = [
            {
                "provider": ln.provider,
                "record_id": ln.record_id,
                "prev_person_id": ln.person_id,
                "prev_method": ln.match_method,
                "prev_score": ln.match_score,
            }
            for ln in src_links
        ]
        affected_keys = [(ln.provider, ln.record_id) for ln in src_links]
        for ln in src_links:
            ln.person_id = target_person_id
            ln.match_method = "manual_merge"
            ln.linked_at = datetime.now(UTC)

        session.add(
            MergeEvent(
                merge_id=merge_id,
                event_type="merge",
                source_person_id=source_person_id,
                target_person_id=target_person_id,
                affected_record_keys_json=json.dumps(affected_keys),
                prev_links_snapshot_json=json.dumps(snapshot),
                reason=reason,
                score=score,
                actor=actor,
                is_reverted=False,
            )
        )
        src_pe = session.get(PersonEntity, source_person_id)
        if src_pe is not None:
            src_pe.is_active = False
            src_pe.updated_at = datetime.now(UTC)

        all_target_keys = [(ln.provider, ln.record_id) for ln in tgt_links] + affected_keys
        tgt_pe = _build_golden_profile_for_keys(session, target_person_id, all_target_keys)
        if tgt_pe is not None:
            tgt_pe.merge_version += 1

        session.add(
            AuditLog(
                actor=actor,
                role="reviewer",
                action="merge_entities",
                target_id=target_person_id,
                details_json=json.dumps({"merge_id": merge_id, "source": source_person_id, "reason": reason}),
            )
        )
    return merge_id


def unmerge_event(
    db: DatabaseManager,
    merge_id: str,
    *,
    actor: str = "system",
    reason: str = "revert_wrong_merge",
) -> dict[str, Any]:
    """Reverse a prior merge event atomically, restoring exact previous links and golden profiles."""
    with db.session() as session:
        ev = session.get(MergeEvent, merge_id)
        if ev is None:
            raise ValueError(f"MergeEvent not found: {merge_id}")
        if ev.is_reverted:
            raise ValueError(f"MergeEvent {merge_id} was already reverted")

        snapshot = json.loads(ev.prev_links_snapshot_json)
        restored_pids: set[str] = set()
        affected_pids: set[str] = {ev.target_person_id}

        for item in snapshot:
            link = session.scalar(
                select(EntityLink).where(
                    EntityLink.provider == item["provider"],
                    EntityLink.record_id == item["record_id"],
                )
            )
            if link is not None:
                affected_pids.add(link.person_id)
                link.person_id = item["prev_person_id"]
                link.match_method = item["prev_method"]
                link.match_score = float(item["prev_score"])
                link.is_active = True
                link.linked_at = datetime.now(UTC)
                restored_pids.add(item["prev_person_id"])
                affected_pids.add(item["prev_person_id"])

        ev.is_reverted = True
        ev.reverted_at = datetime.now(UTC)

        # Rebuild golden profiles cleanly for all affected entities
        _, raw_lookup = _load_er_records(session)
        for pid in affected_pids:
            keys = [
                (ln.provider, ln.record_id)
                for ln in session.scalars(
                    select(EntityLink).where(EntityLink.person_id == pid, EntityLink.is_active.is_(True))
                )
            ]
            pe = _build_golden_profile_for_keys(session, pid, keys, raw_lookup=raw_lookup)
            if pe is not None:
                pe.merge_version += 1

        session.add(
            MergeEvent(
                merge_id=f"unm-{uuid.uuid4().hex[:12]}",
                event_type="unmerge",
                source_person_id=ev.target_person_id,
                target_person_id=ev.source_person_id,
                affected_record_keys_json=ev.affected_record_keys_json,
                prev_links_snapshot_json=json.dumps({"reverted_merge_id": merge_id}),
                reason=reason,
                actor=actor,
            )
        )
        session.add(
            AuditLog(
                actor=actor,
                role="reviewer",
                action="unmerge_event",
                target_id=merge_id,
                details_json=json.dumps({"restored_person_ids": sorted(restored_pids), "reason": reason}),
            )
        )
        return {"reverted_merge_id": merge_id, "restored_person_ids": sorted(restored_pids)}


def split_record_to_new_person(
    db: DatabaseManager,
    provider: str,
    record_id: str,
    *,
    actor: str = "system",
    reason: str = "wrong_record_link",
) -> str:
    """Detach a single erroneously linked record into its own reversible new person entity."""
    with db.session() as session:
        link = session.scalar(
            select(EntityLink).where(EntityLink.provider == provider, EntityLink.record_id == record_id)
        )
        if link is None:
            raise ValueError(f"Link not found for {provider}:{record_id}")
        old_pid = link.person_id
        new_pid = _stable_person_id([(provider, record_id)])
        if new_pid == old_pid:
            new_pid = f"PER-SPL-{uuid.uuid4().hex[:8].upper()}"

        snapshot = [{
            "provider": provider,
            "record_id": record_id,
            "prev_person_id": old_pid,
            "prev_method": link.match_method,
            "prev_score": link.match_score,
        }]
        link.person_id = new_pid
        link.match_method = "manual_split"
        link.match_score = 1.0
        link.linked_at = datetime.now(UTC)

        session.add(
            MergeEvent(
                merge_id=f"spl-{uuid.uuid4().hex[:12]}",
                event_type="split",
                source_person_id=old_pid,
                target_person_id=new_pid,
                affected_record_keys_json=json.dumps([[provider, record_id]]),
                prev_links_snapshot_json=json.dumps(snapshot),
                reason=reason,
                actor=actor,
            )
        )
        _, raw_lookup = _load_er_records(session)
        old_keys = [
            (ln.provider, ln.record_id)
            for ln in session.scalars(
                select(EntityLink).where(EntityLink.person_id == old_pid, EntityLink.is_active.is_(True))
            )
        ]
        _build_golden_profile_for_keys(session, old_pid, old_keys, raw_lookup=raw_lookup)
        _build_golden_profile_for_keys(session, new_pid, [(provider, record_id)], raw_lookup=raw_lookup)
        return new_pid
