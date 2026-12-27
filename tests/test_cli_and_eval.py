"""Tests for the one-run CLI output contract and evaluation regression gate."""

from __future__ import annotations

import csv
import json
from pathlib import Path

from typer.testing import CliRunner

from hiresense.cli import app
from hiresense.evaluation.er_eval import compute_clustering_metrics
from hiresense.evaluation.runner import check_thresholds
from hiresense.schemas import ENRICHED_FIELD_NAMES, VALID_SENIORITY


def test_one_run_cli_writes_valid_contract_outputs(mini_dataset_dir: Path, tmp_path: Path) -> None:
    out_dir = tmp_path / "out"
    db_url = f"sqlite:///{tmp_path / 'cli.db'}"
    runner = CliRunner()
    res = runner.invoke(
        app,
        [
            "run",
            "--input",
            str(mini_dataset_dir),
            "--output",
            str(out_dir),
            "--database-url",
            db_url,
            "--llm-mode",
            "offline",
            "--min-enrich",
            "40",
        ],
    )
    assert res.exit_code == 0, res.output
    mp = out_dir / "matches.csv"
    ep = out_dir / "enriched.jsonl"
    assert mp.exists() and ep.exists()

    with mp.open("r", encoding="utf-8") as fh:
        rows = list(csv.reader(fh))
    assert rows[0] == ["provider", "record_id", "person_id"]
    assert len(rows) > 100

    e_lines = [json.loads(line) for line in ep.read_text(encoding="utf-8").splitlines() if line.strip()]
    assert len(e_lines) >= 40
    for obj in e_lines:
        assert obj["provider"] in ("provider_a", "provider_b", "provider_c")
        for fname in ENRICHED_FIELD_NAMES:
            assert fname in obj
            for sub in ("value", "source_text", "confidence", "model", "prompt_version"):
                assert sub in obj[fname]
        assert obj["seniority"]["value"] in VALID_SENIORITY


def test_clustering_metrics_math() -> None:
    truth = {("a", "1"): "P1", ("b", "1"): "P1", ("a", "2"): "P2", ("b", "2"): "P2"}
    pred = {("a", "1"): "C1", ("b", "1"): "C1", ("a", "2"): "C2", ("b", "2"): "C2"}
    m = compute_clustering_metrics(truth, pred)
    assert m["pairwise_precision"] == 1.0
    assert m["pairwise_recall"] == 1.0
    assert m["pairwise_f1"] == 1.0


def test_regression_gate_fails_when_metrics_drop_below_limits() -> None:
    bad_report = {
        "entity_resolution": {
            "matchers": {
                "rules_baseline": {"held_out_test": {"pairwise_f1": 0.90}},
                "hybrid_logistic_ml": {
                    "held_out_test": {
                        "pairwise_precision": 0.80,
                        "pairwise_recall": 0.70,
                        "pairwise_f1": 0.75,
                        "homonym_false_merges": 3,
                    }
                },
            }
        },
        "extraction": {
            "test": {
                "scored_records": 20,
                "overall_field_accuracy": 0.60,
                "unsupported_value_rate": 0.20,
                "verbatim_grounding_rate": 0.80,
            }
        },
    }
    thresholds = {
        "er_min_precision": 0.94,
        "er_min_recall": 0.90,
        "er_min_f1": 0.92,
        "er_max_homonym_false_merges": 0,
        "er_must_beat_rules_f1": True,
        "extraction_min_field_accuracy": 0.85,
        "extraction_max_unsupported_rate": 0.05,
        "extraction_min_grounding_rate": 0.95,
    }
    violations = check_thresholds(bad_report, thresholds)
    assert len(violations) == 8
