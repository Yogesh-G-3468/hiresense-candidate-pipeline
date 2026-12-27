"""Dagster asset-graph orchestration for the HireSense candidate intelligence pipeline."""

import csv
import json
from pathlib import Path
from typing import Any

from dagster import (
    AssetCheckResult,
    AssetCheckSeverity,
    Config,
    Definitions,
    MaterializeResult,
    RetryPolicy,
    asset,
    asset_check,
    define_asset_job,
)
from sqlalchemy import select

from hiresense.config import load_settings
from hiresense.enrichment.pipeline import enrich_records, select_enrichment_targets
from hiresense.er.resolver import resolve_and_build_golden_records
from hiresense.ingestion.loader import ingest_directory
from hiresense.schemas import ENRICHED_FIELD_NAMES, VALID_SENIORITY
from hiresense.search.embeddings import build_embedding_provider
from hiresense.search.index import HybridSearchIndex
from hiresense.storage.db import DatabaseManager
from hiresense.storage.models import EnrichedField, EntityLink, SourceRecord
from hiresense.storage.object_store import build_object_store


class PipelineRunConfig(Config):
    input_dir: str = "data/raw"
    output_dir: str = "outputs"
    database_url: str = "sqlite:///data/state/hiresense.db"
    llm_mode: str = "auto"
    min_enrich_records: int = 550
    enrichment_mode: str = "improved"
    include_updates: bool = True
    model_path: str = "models/er_model.json"


def _make_runtime(cfg: PipelineRunConfig) -> tuple[Any, DatabaseManager]:
    settings = load_settings(
        database_url=cfg.database_url,
        llm_mode=cfg.llm_mode,
        llm_enrich_min_records=cfg.min_enrich_records,
        output_dir=Path(cfg.output_dir),
    )
    db = DatabaseManager(settings.database_url, embedding_dim=settings.embedding_dim)
    db.init_schema()
    return settings, db


@asset(
    group_name="hiresense_pipeline",
    retry_policy=RetryPolicy(max_retries=2, delay=1.0),
    description="Ingest raw provider JSONL/CSV deliveries into S3-style storage and relational bronze/silver tables.",
)
def ingested_records(config: PipelineRunConfig) -> MaterializeResult:
    settings, db = _make_runtime(config)
    store = build_object_store(settings)
    res = ingest_directory(
        Path(config.input_dir),
        db,
        store,
        settings,
        include_updates=config.include_updates,
    )
    freshness_summary = {f.provider: f.sla_status for f in res.freshness}
    return MaterializeResult(
        metadata={
            "run_id": res.run_id,
            "inserted": res.records_inserted,
            "updated": res.records_updated,
            "skipped": res.records_skipped,
            "late_ignored": res.records_late,
            "deleted": res.records_deleted,
            "quarantined": res.records_quarantined,
            "freshness": json.dumps(freshness_summary),
        }
    )


@asset(
    deps=[ingested_records],
    group_name="hiresense_pipeline",
    retry_policy=RetryPolicy(max_retries=1, delay=1.0),
    description="Schema-validated, verbatim-grounded LLM enrichment with budget enforcement and review queue.",
)
def enriched_candidates(config: PipelineRunConfig) -> MaterializeResult:
    settings, db = _make_runtime(config)
    targets = select_enrichment_targets(db, min_records=config.min_enrich_records)
    stats, _ = enrich_records(db, settings, targets, mode=config.enrichment_mode, persist=True)
    return MaterializeResult(
        metadata={
            "backend": stats.backend,
            "mode": stats.mode,
            "candidates": stats.total_candidates,
            "processed": stats.processed_records,
            "skipped_unchanged": stats.skipped_unchanged,
            "human_overrides_preserved": stats.human_overrides_preserved,
            "review_items_created": stats.review_items_created,
            "estimated_cost_usd": stats.estimated_cost_usd,
        }
    )


@asset(
    deps=[enriched_candidates],
    group_name="hiresense_pipeline",
    description="Entity resolution (blocking, scoring, conflict-aware clustering) and golden person profiles.",
)
def golden_people(config: PipelineRunConfig) -> MaterializeResult:
    _, db = _make_runtime(config)
    mpath = Path(config.model_path) if config.model_path else None
    stats = resolve_and_build_golden_records(db, model_path=mpath)
    return MaterializeResult(
        metadata={
            "active_records": stats.active_records,
            "candidate_pairs": stats.candidate_pairs,
            "clusters_created": stats.clusters_created,
            "multi_record_people": stats.multi_record_people,
            "matcher": stats.matcher_name,
        }
    )


@asset(
    deps=[golden_people],
    group_name="hiresense_pipeline",
    description="Incremental vector + full-text hybrid search index (pgvector HNSW/tsvector or SQLite FTS5).",
)
def search_index(config: PipelineRunConfig) -> MaterializeResult:
    settings, db = _make_runtime(config)
    embedder = build_embedding_provider(settings)
    idx = HybridSearchIndex(db, embedder)
    stats = idx.rebuild(only_changed=True)
    return MaterializeResult(
        metadata={
            "embedder": embedder.name,
            "indexed": stats["indexed"],
            "removed": stats["removed"],
            "total_active": stats["total_active"],
        }
    )


@asset(
    deps=[enriched_candidates, golden_people],
    group_name="hiresense_pipeline",
    description="Export required submission artifacts: outputs/matches.csv and outputs/enriched.jsonl.",
)
def submission_outputs(config: PipelineRunConfig) -> MaterializeResult:
    _, db = _make_runtime(config)
    out_dir = Path(config.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    matches_path = out_dir / "matches.csv"
    enriched_path = out_dir / "enriched.jsonl"

    with db.session() as session:
        links = list(
            session.scalars(
                select(EntityLink)
                .where(EntityLink.is_active.is_(True))
                .order_by(EntityLink.provider, EntityLink.record_id)
            )
        )
        with matches_path.open("w", encoding="utf-8", newline="") as fh:
            writer = csv.writer(fh)
            writer.writerow(["provider", "record_id", "person_id"])
            for ln in links:
                writer.writerow([ln.provider, ln.record_id, ln.person_id])

        # Group enriched fields per (provider, record_id)
        ef_rows = list(
            session.scalars(
                select(EnrichedField)
                .where(EnrichedField.is_current.is_(True))
                .order_by(EnrichedField.provider, EnrichedField.record_id, EnrichedField.field_name)
            )
        )
        src_flags = {
            (r.provider, r.record_id): (r.is_deleted, r.injection_suspected)
            for r in session.scalars(select(SourceRecord))
        }
        grouped: dict[tuple[str, str], dict[str, EnrichedField]] = {}
        for ef in ef_rows:
            key = (ef.provider, ef.record_id)
            if src_flags.get(key, (True, False))[0]:
                continue
            grouped.setdefault(key, {})[ef.field_name] = ef

        count_enriched = 0
        with enriched_path.open("w", encoding="utf-8") as fh:
            for (prov, rid), fmap in sorted(grouped.items()):
                record_obj: dict[str, Any] = {"provider": prov, "record_id": rid}
                for fname in ENRICHED_FIELD_NAMES:
                    ef = fmap.get(fname)
                    if ef is not None:
                        val = json.loads(ef.field_value_json)
                        if fname == "seniority" and val not in VALID_SENIORITY:
                            val = "unknown"
                        record_obj[fname] = {
                            "value": val,
                            "source_text": ef.source_text_quote,
                            "confidence": round(float(ef.confidence), 4),
                            "model": ef.model,
                            "prompt_version": ef.prompt_version,
                        }
                    else:
                        record_obj[fname] = {
                            "value": [] if fname == "skills" else ("unknown" if fname == "seniority" else None),
                            "source_text": None,
                            "confidence": 0.0,
                            "model": "none",
                            "prompt_version": "none",
                        }
                record_obj["prompt_injection_suspected"] = bool(src_flags.get((prov, rid), (False, False))[1])
                fh.write(json.dumps(record_obj, ensure_ascii=False) + "\n")
                count_enriched += 1

    return MaterializeResult(
        metadata={
            "matches_csv": str(matches_path),
            "matches_rows": len(links),
            "enriched_jsonl": str(enriched_path),
            "enriched_rows": count_enriched,
        }
    )


@asset_check(asset=submission_outputs)
def check_outputs_contract(config: PipelineRunConfig) -> AssetCheckResult:
    """Verify matches.csv header and enriched.jsonl seniority enum contract."""
    out_dir = Path(config.output_dir)
    mp = out_dir / "matches.csv"
    ep = out_dir / "enriched.jsonl"
    if not mp.exists() or not ep.exists():
        return AssetCheckResult(
            passed=False,
            severity=AssetCheckSeverity.ERROR,
            metadata={"reason": "Missing output files"},
        )
    with mp.open("r", encoding="utf-8") as fh:
        header = next(csv.reader(fh), [])
    if header != ["provider", "record_id", "person_id"]:
        return AssetCheckResult(passed=False, metadata={"bad_header": str(header)})
    bad_sen = 0
    rows = 0
    for line in ep.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        rows += 1
        obj = json.loads(line)
        if obj.get("seniority", {}).get("value") not in VALID_SENIORITY:
            bad_sen += 1
    return AssetCheckResult(
        passed=(bad_sen == 0 and rows > 0),
        metadata={"enriched_rows": rows, "invalid_seniority_count": bad_sen},
    )


candidate_pipeline_job = define_asset_job(
    name="candidate_pipeline_job",
    selection=[ingested_records, enriched_candidates, golden_people, search_index, submission_outputs],
)

defs = Definitions(
    assets=[ingested_records, enriched_candidates, golden_people, search_index, submission_outputs],
    asset_checks=[check_outputs_contract],
    jobs=[candidate_pipeline_job],
)


def run_dagster_pipeline(cfg: PipelineRunConfig) -> bool:
    """Execute the full Dagster asset graph in-process using an ephemeral isolated instance."""
    from dagster import DagsterInstance

    run_config = {
        "ops": {
            "ingested_records": {"config": cfg.model_dump()},
            "enriched_candidates": {"config": cfg.model_dump()},
            "golden_people": {"config": cfg.model_dump()},
            "search_index": {"config": cfg.model_dump()},
            "submission_outputs": {"config": cfg.model_dump()},
            "submission_outputs_check_outputs_contract": {"config": cfg.model_dump()},
        }
    }
    with DagsterInstance.ephemeral() as instance:
        resolved_job = defs.resolve_job_def("candidate_pipeline_job")
        result = resolved_job.execute_in_process(
            instance=instance,
            run_config=run_config,
        )
        return bool(result.success)
