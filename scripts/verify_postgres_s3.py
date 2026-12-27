"""Live end-to-end verification against real PostgreSQL 17 + pgvector HNSW + SeaweedFS S3 (boto3)."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

from sqlalchemy import select, text

from hiresense.config import load_settings
from hiresense.er.resolver import resolve_and_build_golden_records
from hiresense.evaluation.runner import run_full_evaluation
from hiresense.ingestion.loader import ingest_directory
from hiresense.search.embeddings import build_embedding_provider
from hiresense.search.index import HybridSearchIndex
from hiresense.storage.db import DatabaseManager
from hiresense.storage.models import EnrichedField, ReviewQueueItem
from hiresense.storage.object_store import Boto3S3Store

PG_URL = os.environ.get(
    "PG_TEST_URL", "postgresql+psycopg://hiresense:hiresense@localhost:5432/hiresense"
)
S3_ENDPOINT = os.environ.get("S3_TEST_ENDPOINT", "http://localhost:9000")
SQLITE_URL = "sqlite:///data/state/hiresense.db"


def main() -> None:
    print("=== 1) Initialize PostgreSQL 17 + pgvector HNSW + tsvector GIN ===")
    settings = load_settings(
        database_url=PG_URL,
        object_store_backend="s3",
        s3_bucket="hiresense-raw",
        s3_endpoint_url=S3_ENDPOINT,
        s3_access_key_id="any",
        s3_secret_access_key="any",
        s3_region="us-east-1",
    )
    pg_db = DatabaseManager(settings.database_url, embedding_dim=settings.embedding_dim)
    pg_db.init_schema()

    with pg_db.engine.connect() as conn:
        pg_ver = conn.execute(text("SELECT version()")).scalar_one()
        ext_ver = conn.execute(
            text("SELECT extversion FROM pg_extension WHERE extname='vector'")
        ).scalar_one()
        idx_names = [
            row[0]
            for row in conn.execute(
                text(
                    "SELECT indexname FROM pg_indexes WHERE tablename='candidate_search_pg' ORDER BY indexname"
                )
            ).fetchall()
        ]
    print(f"PostgreSQL: {pg_ver.split(',')[0]} | pgvector: {ext_ver}")
    print(f"candidate_search_pg indexes: {idx_names}")

    print("\n=== 2) Verify Boto3S3Store against SeaweedFS S3 (http://localhost:9000) ===")
    s3_store = Boto3S3Store(
        bucket=settings.s3_bucket,
        endpoint_url=settings.s3_endpoint_url,
        access_key_id=settings.s3_access_key_id,
        secret_access_key=settings.s3_secret_access_key,
        region=settings.s3_region,
    )
    probe = s3_store.put_object(
        "healthcheck/probe.txt", b"hiresense-s3-ok", content_type="text/plain"
    )
    assert s3_store.exists(probe.key)
    assert s3_store.get_object(probe.key) == b"hiresense-s3-ok"

    print("\n=== 3) Ingest full 10,000-record dataset + updates via SeaweedFS S3 -> PostgreSQL ===")
    ing_res = ingest_directory(
        Path("data/raw"), pg_db, s3_store, settings, include_updates=True
    )
    print(
        f"Ingest: seen={ing_res.records_seen}, inserted={ing_res.records_inserted}, "
        f"updated={ing_res.records_updated}, skipped={ing_res.records_skipped}, "
        f"late={ing_res.records_late}, deleted={ing_res.records_deleted}, "
        f"quarantined={ing_res.records_quarantined}"
    )
    raw_keys = s3_store.list_objects("raw/")
    print(f"S3 objects uploaded under raw/: {len(raw_keys)} -> {raw_keys}")

    # Idempotency check on PG
    ing_rerun = ingest_directory(
        Path("data/raw"), pg_db, s3_store, settings, include_updates=True
    )
    assert ing_rerun.records_inserted == 0 and ing_rerun.records_updated == 0
    print("PG idempotent rerun verified (0 inserts, 0 updates).")

    print("\n=== 4) Sync 550 real qwen2.5 enriched fields & review items from SQLite -> PostgreSQL ===")
    sq_db = DatabaseManager(SQLITE_URL, embedding_dim=settings.embedding_dim)
    with sq_db.session() as s_sq, pg_db.session() as s_pg:
        existing_ef = s_pg.execute(text("SELECT COUNT(*) FROM enriched_fields")).scalar_one()
        if existing_ef == 0:
            ef_rows = list(s_sq.scalars(select(EnrichedField)))
            for r in ef_rows:
                s_pg.add(
                    EnrichedField(
                        provider=r.provider,
                        record_id=r.record_id,
                        field_name=r.field_name,
                        field_value_json=r.field_value_json,
                        source_text_quote=r.source_text_quote,
                        confidence=r.confidence,
                        ground_verified=r.ground_verified,
                        model=r.model,
                        prompt_version=r.prompt_version,
                        input_hash=r.input_hash,
                        origin=r.origin,
                        is_current=r.is_current,
                        created_at=r.created_at,
                    )
                )
            rq_rows = list(s_sq.scalars(select(ReviewQueueItem)))
            for r in rq_rows:
                if s_pg.get(ReviewQueueItem, r.review_id) is None:
                    s_pg.add(
                        ReviewQueueItem(
                            review_id=r.review_id,
                            provider=r.provider,
                            record_id=r.record_id,
                            field_name=r.field_name,
                            proposed_value_json=r.proposed_value_json,
                            source_text_quote=r.source_text_quote,
                            confidence=r.confidence,
                            reason=r.reason,
                            status=r.status,
                            reviewer_decision_json=r.reviewer_decision_json,
                            reviewer_id=r.reviewer_id,
                            reviewer_note=r.reviewer_note,
                            applies_to_input_hash=r.applies_to_input_hash,
                            created_at=r.created_at,
                            decided_at=r.decided_at,
                        )
                    )
            print(f"Synced {len(ef_rows)} enriched_fields and {len(rq_rows)} review_queue items.")
        else:
            print(f"PostgreSQL already has {existing_ef} enriched_fields rows.")
    sq_db.dispose()

    print("\n=== 5) Entity resolution + pgvector HNSW + tsvector GIN hybrid index rebuild ===")
    er_stats = resolve_and_build_golden_records(pg_db, model_path=Path("models/er_model.json"))
    print("PG ER stats:", er_stats)
    embedder = build_embedding_provider(settings)
    search_idx = HybridSearchIndex(pg_db, embedder)
    idx_stats = search_idx.rebuild(only_changed=True)
    print("PG vector/FTS index stats:", idx_stats)

    hits = search_idx.search(
        "senior Java engineers in Bengaluru",
        mode="hybrid",
        city="Bengaluru",
        seniority="senior",
        skills=["Java"],
        limit=3,
    )
    print("PG Hybrid RRF top 3:", [(h.person_id, h.canonical_name, h.canonical_company, h.score) for h in hits])
    assert len(hits) == 3

    print("\n=== 6) Full regression-gated evaluation directly on PostgreSQL + pgvector ===")
    report, violations = run_full_evaluation(
        settings,
        pg_db,
        truth_csv=Path("data/raw/updates/truth_updates.csv"),
        gold_labels_path=Path("data/labels/extraction_gold.jsonl"),
        enriched_jsonl_path=Path("eval/exp_improved_gold.jsonl"),
        thresholds_path=Path("eval/thresholds.json"),
        model_path=Path("models/er_model.json"),
        queries_path=Path("eval/search_queries.jsonl"),
    )
    Path("eval/pg_latest_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print("PG search modes:", json.dumps(report["search"]["modes"], indent=2))
    print("PG ER ML held_out_test:", json.dumps(report["entity_resolution"]["matchers"]["hybrid_logistic_ml"]["held_out_test"], indent=2))
    print("PG gate_passed:", report["gate_passed"], "violations:", violations)
    assert report["gate_passed"], f"PG gate failed: {violations}"

    print("\n=== 7) Independent stdio MCP client demo directly against PostgreSQL + pgvector ===")
    env = dict(os.environ)
    env["DATABASE_URL"] = PG_URL
    proc = subprocess.run(
        [sys.executable, "scripts/demo_mcp_client.py"],
        env=env,
        capture_output=True,
        text=True,
        check=True,
    )
    print(proc.stdout)

    # Clean up the demo proposal row created in PG
    with pg_db.engine.begin() as conn:
        conn.execute(text("DELETE FROM correction_proposals"))
        conn.execute(text("DELETE FROM review_queue WHERE reason='correction_proposal'"))
    pg_db.dispose()
    print("=== ALL LIVE POSTGRES + PGVECTOR + SEAWEEDFS S3 CHECKS PASSED! ===")


if __name__ == "__main__":
    main()
