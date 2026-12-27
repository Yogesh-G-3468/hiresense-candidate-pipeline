"""Unified evaluation runner with regression gate (exits non-zero if thresholds fail)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from hiresense.config import Settings
from hiresense.er.matchers import FellegiSunterMatcher, LogisticERMatcher, RulesBaselineMatcher
from hiresense.evaluation.er_eval import compare_er_matchers
from hiresense.evaluation.extraction_eval import evaluate_extraction
from hiresense.evaluation.search_eval import evaluate_search_modes
from hiresense.search.embeddings import build_embedding_provider
from hiresense.search.index import HybridSearchIndex
from hiresense.storage.db import DatabaseManager


def check_thresholds(report: dict[str, Any], thresholds: dict[str, Any]) -> list[str]:
    """Compare measured metrics against stated quality limits; return list of violations."""
    violations: list[str] = []
    er = report.get("entity_resolution", {}).get("matchers", {})
    ml = er.get("hybrid_logistic_ml", {}).get("held_out_test", {})
    rules = er.get("rules_baseline", {}).get("held_out_test", {})

    if "er_min_precision" in thresholds and ml:
        if ml["pairwise_precision"] < thresholds["er_min_precision"]:
            violations.append(
                f"ER pairwise_precision {ml['pairwise_precision']} < {thresholds['er_min_precision']}"
            )
    if "er_min_recall" in thresholds and ml:
        if ml["pairwise_recall"] < thresholds["er_min_recall"]:
            violations.append(
                f"ER pairwise_recall {ml['pairwise_recall']} < {thresholds['er_min_recall']}"
            )
    if "er_min_f1" in thresholds and ml:
        if ml["pairwise_f1"] < thresholds["er_min_f1"]:
            violations.append(f"ER pairwise_f1 {ml['pairwise_f1']} < {thresholds['er_min_f1']}")
    if "er_max_homonym_false_merges" in thresholds and ml:
        if ml["homonym_false_merges"] > thresholds["er_max_homonym_false_merges"]:
            violations.append(
                f"ER homonym_false_merges {ml['homonym_false_merges']} > {thresholds['er_max_homonym_false_merges']}"
            )
    if "er_max_seeded_homonym_false_merges" in thresholds and ml and "seeded_homonym_false_merges" in ml:
        if ml["seeded_homonym_false_merges"] > thresholds["er_max_seeded_homonym_false_merges"]:
            violations.append(
                f"ER seeded_homonym_false_merges {ml['seeded_homonym_false_merges']} > {thresholds['er_max_seeded_homonym_false_merges']}"
            )
    if rules and ml and thresholds.get("er_must_beat_rules_f1", False):
        if ml["pairwise_f1"] <= rules["pairwise_f1"]:
            violations.append(
                f"ER hybrid_logistic_ml F1 {ml['pairwise_f1']} did not beat rules_baseline {rules['pairwise_f1']}"
            )

    ext_test = report.get("extraction", {}).get("test")
    if ext_test and ext_test.get("scored_records", 0) > 0:
        if "extraction_min_field_accuracy" in thresholds:
            if ext_test["overall_field_accuracy"] < thresholds["extraction_min_field_accuracy"]:
                violations.append(
                    f"Extraction held-out accuracy {ext_test['overall_field_accuracy']} < {thresholds['extraction_min_field_accuracy']}"
                )
        if "extraction_max_unsupported_rate" in thresholds:
            if ext_test["unsupported_value_rate"] > thresholds["extraction_max_unsupported_rate"]:
                violations.append(
                    f"Extraction unsupported_value_rate {ext_test['unsupported_value_rate']} > {thresholds['extraction_max_unsupported_rate']}"
                )
        if "extraction_min_grounding_rate" in thresholds:
            if ext_test["verbatim_grounding_rate"] < thresholds["extraction_min_grounding_rate"]:
                violations.append(
                    f"Extraction verbatim_grounding_rate {ext_test['verbatim_grounding_rate']} < {thresholds['extraction_min_grounding_rate']}"
                )

    srch = report.get("search", {}).get("modes", {}).get("hybrid")
    if srch and "search_min_ndcg_at_10" in thresholds:
        if srch["ndcg_at_10"] < thresholds["search_min_ndcg_at_10"]:
            violations.append(
                f"Hybrid search nDCG@10 {srch['ndcg_at_10']} < {thresholds['search_min_ndcg_at_10']}"
            )
    return violations


def run_full_evaluation(
    settings: Settings,
    db: DatabaseManager,
    *,
    truth_csv: Path,
    gold_labels_path: Path,
    enriched_jsonl_path: Path,
    thresholds_path: Path,
    model_path: Path | None = None,
    queries_path: Path | None = None,
) -> tuple[dict[str, Any], list[str]]:
    """Run ER, extraction (dev & held-out test), and hybrid search evaluations + regression check."""
    ml_matcher = LogisticERMatcher.load_json(model_path) if (model_path and model_path.exists()) else LogisticERMatcher()
    er_report = compare_er_matchers(
        db,
        truth_csv,
        matchers=[RulesBaselineMatcher(), FellegiSunterMatcher(), ml_matcher],
    )

    ext_report: dict[str, Any] = {}
    if gold_labels_path.exists() and enriched_jsonl_path.exists():
        ext_report = {
            "dev": evaluate_extraction(gold_labels_path, enriched_jsonl_path, split="dev"),
            "test": evaluate_extraction(gold_labels_path, enriched_jsonl_path, split="test"),
            "all": evaluate_extraction(gold_labels_path, enriched_jsonl_path, split=None),
        }

    embedder = build_embedding_provider(settings)
    idx = HybridSearchIndex(db, embedder)
    search_report = evaluate_search_modes(db, idx, queries_path=queries_path)

    report = {
        "entity_resolution": er_report,
        "extraction": ext_report,
        "search": search_report,
    }
    thresholds = json.loads(thresholds_path.read_text(encoding="utf-8")) if thresholds_path.exists() else {}
    violations = check_thresholds(report, thresholds)
    report["thresholds"] = thresholds
    report["gate_passed"] = len(violations) == 0
    report["violations"] = violations
    return report, violations
