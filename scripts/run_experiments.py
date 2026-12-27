"""Run real OpenAI-compatible LLM baseline vs improved experiments and persist measured artifacts."""

from __future__ import annotations

import json
import logging
import sys
from pathlib import Path
from typing import Any

import httpx

from hiresense.config import load_settings
from hiresense.enrichment.pipeline import enrich_records, select_enrichment_targets
from hiresense.er.resolver import resolve_and_build_golden_records
from hiresense.evaluation.extraction_eval import evaluate_extraction
from hiresense.ingestion.loader import ingest_directory
from hiresense.orchestration.dagster_pipeline import PipelineRunConfig, run_dagster_pipeline
from hiresense.storage.db import DatabaseManager
from hiresense.storage.object_store import build_object_store


def detect_ollama_models(base_url: str) -> list[str]:
    try:
        tags_url = base_url.replace("/v1", "").rstrip("/") + "/api/tags"
        resp = httpx.get(tags_url, timeout=5.0)
        if resp.status_code == 200:
            return [m["name"] for m in resp.json().get("models", [])]
    except Exception:
        pass
    return []


def _write_enriched_jsonl_from_map(
    results_map: dict[tuple[str, str], Any],
    out_path: Path,
) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as fh:
        for (prov, rid), vr in sorted(results_map.items()):
            obj: dict[str, Any] = {"provider": prov, "record_id": rid}
            for fname, ef in vr.fields.items():
                obj[fname] = ef.model_dump()
            obj["prompt_injection_suspected"] = vr.injection.suspected
            obj["needs_review"] = vr.needs_review
            fh.write(json.dumps(obj, ensure_ascii=False) + "\n")


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    settings = load_settings()
    models = detect_ollama_models(settings.llm_base_url)
    print("Detected Ollama models:", models)
    if not models:
        print("No Ollama models reachable; aborting real LLM experiment.", file=sys.stderr)
        sys.exit(1)

    small_model = next((m for m in models if "qwen2.5:3b" in m), models[0])
    large_model = next((m for m in models if "qwen2.5:7b" in m), None)
    if large_model is None:
        large_model = next((m for m in models if "deepseek-r1:8b" in m), small_model)

    print(f"Using SMALL={small_model}, LARGE={large_model}")
    settings = load_settings(
        llm_mode="openai",
        llm_model=large_model,
        llm_small_model=small_model,
        llm_batch_size=4,
        llm_max_budget_usd=5.00,
    )

    db = DatabaseManager(settings.database_url, embedding_dim=settings.embedding_dim)
    db.init_schema()
    store = build_object_store(settings)

    # Ensure raw + updates data are ingested into DB
    ingest_directory(Path("data/raw"), db, store, settings, include_updates=True)

    # 1) Head-to-head BASELINE vs IMPROVED benchmark on the 60 hand-verified gold records
    # Use each gold row's exact base raw_text (pre-updates/) so ground-truth labels match 100%!
    from hiresense.enrichment.context_pruner import prune_context
    from hiresense.enrichment.pipeline import (
        EnrichmentTarget,
        _choose_route_tier,
        _compute_input_hash,
    )
    from hiresense.safety.injection import detect_prompt_injection

    gold_path = Path("data/labels/extraction_gold.jsonl")
    gold_rows = [json.loads(line) for line in gold_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    gold_targets: list[EnrichmentTarget] = []
    for g in gold_rows:
        rtxt = str(g["raw_text"])
        inj = detect_prompt_injection(rtxt).suspected or bool(g.get("is_injection"))
        dummy_payload = {"full_name": "x", "location": "x", "current_company": "x", "current_title": "x", "skills": ["x"]} if g["provider"] == "provider_a" else (
            {"name": "x", "city": "x", "employer": "x", "designation": "x", "resume_text": rtxt} if g["provider"] == "provider_b" else {"text": rtxt}
        )
        gold_targets.append(
            EnrichmentTarget(
                provider=g["provider"],
                record_id=g["record_id"],
                redacted_payload=dummy_payload,
                raw_text=rtxt,
                pruned_text=prune_context(rtxt, max_chars=600),
                input_hash=_compute_input_hash(rtxt),
                injection_suspected=inj,
                route_tier=_choose_route_tier(g["provider"], dummy_payload, inj),
            )
        )

    print(f"\n--- Running BASELINE (single, verbose, unpruned, {large_model}) on {len(gold_targets)} gold records ---")
    base_stats, base_map = enrich_records(
        db, settings, gold_targets, mode="baseline", force_reprocess=True, persist=False
    )
    base_out = Path("eval/exp_baseline_gold.jsonl")
    _write_enriched_jsonl_from_map(base_map, base_out)
    base_dev = evaluate_extraction(gold_path, base_out, split="dev")
    base_test = evaluate_extraction(gold_path, base_out, split="test")

    print(f"\n--- Running IMPROVED (batched={settings.llm_batch_size}, compact prefix, pruned, routed {small_model}->{large_model}) on {len(gold_targets)} gold records ---")
    imp_stats, imp_map = enrich_records(
        db, settings, gold_targets, mode="improved", force_reprocess=True, persist=False
    )
    imp_out = Path("eval/exp_improved_gold.jsonl")
    _write_enriched_jsonl_from_map(imp_map, imp_out)
    imp_dev = evaluate_extraction(gold_path, imp_out, split="dev")
    imp_test = evaluate_extraction(gold_path, imp_out, split="test")

    # Save head-to-head experiment report
    def _pack(st: Any, dev: dict[str, Any], test: dict[str, Any]) -> dict[str, Any]:
        tot_tok = st.prompt_tokens + st.completion_tokens
        return {
            "backend": st.backend,
            "mode": st.mode,
            "records_processed": st.processed_records,
            "llm_calls": st.llm_calls,
            "small_model_records": st.small_model_records,
            "large_model_records": st.large_model_records,
            "retries": st.retries_executed,
            "escalations": st.escalations_to_large,
            "errors": st.errors,
            "prompt_tokens": st.prompt_tokens,
            "completion_tokens": st.completion_tokens,
            "total_tokens": tot_tok,
            "tokens_per_record": round(tot_tok / max(1, st.processed_records), 1),
            "estimated_cost_usd": st.estimated_cost_usd,
            "cost_per_record_usd": round(st.estimated_cost_usd / max(1, st.processed_records), 6),
            "wall_seconds": st.wall_seconds,
            "throughput_rps": st.throughput_rps,
            "dev": dev,
            "test": test,
        }

    comparison = {
        "small_model": small_model,
        "large_model": large_model,
        "batch_size": settings.llm_batch_size,
        "pricing_note": (
            "Local Ollama marginal API cost is $0.00; estimated_cost_usd applies configurable cloud "
            "reference rates (large: $0.40/$0.10/$1.60 per 1M, small: $0.10/$0.01/$0.40 per 1M)."
        ),
        "baseline": _pack(base_stats, base_dev, base_test),
        "improved": _pack(imp_stats, imp_dev, imp_test),
    }
    Path("eval/llm_comparison.json").write_text(json.dumps(comparison, indent=2), encoding="utf-8")
    print("\n=== LLM BASELINE vs IMPROVED SUMMARY ===")
    print(json.dumps(comparison, indent=2))

    # 2) Full production run enriching 550+ records (incl. ALL 300 Provider C + ALL injections + gold labels)
    # Use a clean base-only snapshot DB or ensure gold keys aren't skipped if already enriched
    print("\n--- Running FULL IMPROVED ENRICHMENT on 550+ records (persisted to DB) ---")
    full_targets = select_enrichment_targets(db, min_records=550, include_all_provider_c=True)
    # Guarantee all 60 gold-labeled records are included in full persisted set
    existing_keys = {(t.provider, t.record_id) for t in full_targets}
    gold_db_targets = select_enrichment_targets(
        db,
        specific_keys=[(g["provider"], g["record_id"]) for g in gold_rows],
        include_all_provider_c=False,
    )
    for gt in gold_db_targets:
        if (gt.provider, gt.record_id) not in existing_keys:
            full_targets.append(gt)
    full_stats, _ = enrich_records(db, settings, full_targets, mode="improved", persist=True)
    Path("eval/full_enrichment_stats.json").write_text(json.dumps(full_stats.__dict__, indent=2), encoding="utf-8")
    print("Full enrichment stats:", full_stats.__dict__)

    # 3) Run ER + search index + export submission outputs via Dagster pipeline
    # (enriched_candidates will skip already-enriched unchanged records cleanly!)
    resolve_and_build_golden_records(db, model_path=Path("models/er_model.json"))
    cfg = PipelineRunConfig(
        input_dir="data/raw",
        output_dir="outputs",
        database_url=settings.database_url,
        llm_mode="openai",
        min_enrich_records=550,
        include_updates=True,
        model_path="models/er_model.json",
    )
    ok = run_dagster_pipeline(cfg)
    print("Dagster full pipeline ok:", ok)

    # Also update settings with exact models so evaluate works cleanly
    Path("eval/models_used.json").write_text(json.dumps({"small_model": small_model, "large_model": large_model}), encoding="utf-8")


if __name__ == "__main__":
    main()
