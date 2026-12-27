"""Tests for ER normalization, homonym guards, ML vs Rules, Fellegi-Sunter, and reversible merge/unmerge/split."""

from __future__ import annotations

from pathlib import Path

from sqlalchemy import select

from hiresense.config import Settings
from hiresense.er.blocking import ERRecord
from hiresense.er.clustering import cluster_scored_pairs
from hiresense.er.matchers import FellegiSunterMatcher, LogisticERMatcher, RulesBaselineMatcher
from hiresense.er.normalizers import (
    normalize_city,
    normalize_company,
    normalize_title,
    parse_name_parts,
)
from hiresense.er.resolver import (
    merge_entities,
    resolve_and_build_golden_records,
    split_record_to_new_person,
    unmerge_event,
)
from hiresense.er.train import train_logistic_matcher
from hiresense.evaluation.er_eval import compare_er_matchers
from hiresense.ingestion.loader import ingest_directory
from hiresense.storage.db import DatabaseManager
from hiresense.storage.models import EntityLink, PersonEntity
from hiresense.storage.object_store import LocalS3Store


def test_normalizers_handle_company_renames_cities_titles_and_names() -> None:
    assert normalize_company("Alphabet Inc.") == "Google"
    assert normalize_company("Twitter Inc.") == "X"
    assert normalize_company("Facebook India") == "Meta"
    assert normalize_company("Tata Consultancy Services") == "TCS"
    assert normalize_company("One97 Communications Ltd") == "Paytm"
    assert normalize_company("Bundl Technologies Pvt Ltd") == "Swiggy"
    assert normalize_city("BLR") == "Bengaluru"
    assert normalize_city("Bombay") == "Mumbai"
    assert normalize_city("Gurgaon, HR") == "Gurugram"
    assert normalize_title("SDE-3") == ("Senior Software Engineer", "senior")
    assert normalize_title("Member of Technical Staff") == ("Member of Technical Staff", "unknown")
    assert parse_name_parts("Sharma, Rahul")[0] == "rahul sharma"
    assert parse_name_parts("Dr. Bob Smith")[0] == "robert smith"
    assert parse_name_parts("José Garcia")[0] == "jose garcia"


def test_homonym_cannot_link_prevents_transitive_chaining() -> None:
    def _rec(idx: int, name: str, email: str | None, phone: str | None) -> ERRecord:
        return ERRecord(
            idx=idx, provider="provider_a", record_id=f"R-{idx}", name_raw=name,
            name_full_norm=name.lower(), first_canon=name.split()[0].lower(), last_norm=name.split()[-1].lower(),
            first_is_initial=False, email_norm=email, email_local=(email.split("@")[0] if email else ""),
            phone_norm=phone, city_norm="Bengaluru", company_norm="Infosys", title_norm="Engineer",
            seniority="mid", skills_norm=frozenset({"java"}), years_exp=5.0, updated_at="2026-12-01",
            text_for_blocking=name.lower(),
        )

    # A and B share email; B bridges to C with missing email; C shouldn't merge into A if C has conflicting phone!
    r0 = _rec(0, "Rahul Sharma", "rahul.one@example.com", "1111111111")
    r1 = _rec(1, "Rahul Sharma", "rahul.one@example.com", None)
    r2 = _rec(2, "Rahul Sharma", "rahul.two@example.com", "2222222222")
    edges = [(0, 1, 0.99, {}), (1, 2, 0.90, {})]
    clusters, _ = cluster_scored_pairs([r0, r1, r2], edges, threshold=0.7, use_conflict_guard=True)
    assert len(clusters) == 2  # {0,1} and {2} kept strictly separate!


def test_ml_matcher_beats_rules_and_zero_homonym_false_merges(
    mini_dataset_dir: Path, tmp_path: Path, tmp_db: DatabaseManager, tmp_store: LocalS3Store, tmp_settings: Settings
) -> None:
    ingest_directory(mini_dataset_dir, tmp_db, tmp_store, tmp_settings, include_updates=False)
    truth_csv = mini_dataset_dir / "truth.csv"
    model_path = tmp_path / "er_model.json"
    meta = train_logistic_matcher(tmp_db, truth_csv, model_path, train_ratio=0.4, seed=42)
    assert model_path.exists()
    assert meta["train_people"] > 0

    ml = LogisticERMatcher.load_json(model_path)
    report = compare_er_matchers(
        tmp_db, truth_csv, [RulesBaselineMatcher(), FellegiSunterMatcher(), ml], train_ratio=0.4, seed=42
    )
    rules_m = report["matchers"]["rules_baseline"]["held_out_test"]
    ml_m = report["matchers"]["hybrid_logistic_ml"]["held_out_test"]
    fs_m = report["matchers"]["fellegi_sunter_em"]["held_out_test"]
    assert ml_m["pairwise_f1"] >= rules_m["pairwise_f1"]
    assert ml_m["homonym_false_merges"] == 0
    assert fs_m["pairwise_f1"] > 0.70


def test_reversible_merge_unmerge_restores_exact_links(
    mini_dataset_dir: Path, tmp_db: DatabaseManager, tmp_store: LocalS3Store, tmp_settings: Settings
) -> None:
    ingest_directory(mini_dataset_dir, tmp_db, tmp_store, tmp_settings, include_updates=False)
    resolve_and_build_golden_records(tmp_db)

    with tmp_db.session() as session:
        pids = [p.person_id for p in session.scalars(select(PersonEntity).where(PersonEntity.is_active.is_(True)).limit(2))]
    p1, p2 = pids[0], pids[1]

    merge_id = merge_entities(tmp_db, p1, p2, actor="tester", reason="wrong test merge")
    with tmp_db.session() as session:
        assert session.get(PersonEntity, p1).is_active is False
        merged_links = list(session.scalars(select(EntityLink).where(EntityLink.person_id == p2, EntityLink.is_active.is_(True))))
        assert len(merged_links) >= 2

    res = unmerge_event(tmp_db, merge_id, actor="tester", reason="undo mistake")
    assert p1 in res["restored_person_ids"]
    with tmp_db.session() as session:
        assert session.get(PersonEntity, p1).is_active is True
        assert session.get(PersonEntity, p2).is_active is True


def test_split_record_detaches_wrongly_linked_record(
    mini_dataset_dir: Path, tmp_db: DatabaseManager, tmp_store: LocalS3Store, tmp_settings: Settings
) -> None:
    ingest_directory(mini_dataset_dir, tmp_db, tmp_store, tmp_settings, include_updates=False)
    resolve_and_build_golden_records(tmp_db)

    with tmp_db.session() as session:
        all_links = list(session.scalars(select(EntityLink).where(EntityLink.is_active.is_(True))))
        by_pid: dict[str, list[EntityLink]] = {}
        for ln in all_links:
            by_pid.setdefault(ln.person_id, []).append(ln)
        multi = next(v for v in by_pid.values() if len(v) >= 2)
        victim = multi[0]
        old_pid = victim.person_id

    new_pid = split_record_to_new_person(tmp_db, victim.provider, victim.record_id, actor="tester")
    assert new_pid != old_pid
    with tmp_db.session() as session:
        ln_after = session.scalar(
            select(EntityLink).where(EntityLink.provider == victim.provider, EntityLink.record_id == victim.record_id)
        )
        assert ln_after is not None and ln_after.person_id == new_pid
        assert session.get(PersonEntity, new_pid).is_active is True
