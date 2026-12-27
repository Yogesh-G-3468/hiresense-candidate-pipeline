"""HireSense CLI: single-command pipeline execution, evaluation gate, human review, merges, and MCP."""

from __future__ import annotations

import json
from pathlib import Path

import typer
from rich.console import Console
from rich.table import Table

from hiresense.config import load_settings
from hiresense.data_gen.generator import generate_dataset
from hiresense.er.resolver import merge_entities, split_record_to_new_person, unmerge_event
from hiresense.er.train import train_logistic_matcher
from hiresense.evaluation.runner import run_full_evaluation
from hiresense.ingestion.freshness import compute_provider_freshness
from hiresense.orchestration.dagster_pipeline import PipelineRunConfig, run_dagster_pipeline
from hiresense.review import decide_review_item, list_pending_reviews
from hiresense.safety.redaction import configure_safe_logging
from hiresense.storage.db import DatabaseManager

app = typer.Typer(name="hiresense", help="Candidate data intelligence pipeline CLI.")
review_app = typer.Typer(help="Human review queue & agent correction proposal approval.")
app.add_typer(review_app, name="review")
console = Console()


@app.command("generate-data")
def cmd_generate_data(
    output: Path = typer.Option(Path("data/raw"), "--output", "-o"),
    seed: int = typer.Option(42, "--seed"),
) -> None:
    """Generate the repeatable ~10,000-record synthetic dataset + updates/ + truth.csv."""
    summary = generate_dataset(output, seed=seed)
    console.print_json(data=summary)


@app.command("run")
def cmd_run(
    input_dir: Path = typer.Option(Path("data/raw"), "--input", "-i", help="Input folder containing provider files."),
    output_dir: Path = typer.Option(Path("outputs"), "--output", "-o", help="Output folder for matches.csv & enriched.jsonl."),
    database_url: str | None = typer.Option(None, "--database-url"),
    llm_mode: str | None = typer.Option(None, "--llm-mode", help="auto | openai | offline"),
    min_enrich: int | None = typer.Option(None, "--min-enrich"),
    include_updates: bool = typer.Option(True, "--include-updates/--no-updates"),
    model_path: Path = typer.Option(Path("models/er_model.json"), "--model-path"),
) -> None:
    """ONE-RUN COMMAND: execute the full Dagster pipeline and write matches.csv + enriched.jsonl."""
    configure_safe_logging()
    settings = load_settings()
    cfg = PipelineRunConfig(
        input_dir=str(input_dir),
        output_dir=str(output_dir),
        database_url=database_url or settings.database_url,
        llm_mode=llm_mode or settings.llm_mode,
        min_enrich_records=min_enrich if min_enrich is not None else settings.llm_enrich_min_records,
        include_updates=include_updates,
        model_path=str(model_path),
    )
    ok = run_dagster_pipeline(cfg)
    if not ok:
        console.print("[red]Pipeline failed.[/red]")
        raise typer.Exit(code=1)
    console.print(
        f"[green]Pipeline succeeded.[/green] Outputs written to {output_dir / 'matches.csv'} and {output_dir / 'enriched.jsonl'}"
    )


@app.command("train-er")
def cmd_train_er(
    truth_csv: Path = typer.Option(Path("data/raw/truth.csv"), "--truth"),
    output_model: Path = typer.Option(Path("models/er_model.json"), "--output"),
    database_url: str | None = typer.Option(None, "--database-url"),
) -> None:
    """Train leakage-free grouped-by-person ER Logistic Regression model (exports pure JSON)."""
    settings = load_settings()
    db = DatabaseManager(database_url or settings.database_url, embedding_dim=settings.embedding_dim)
    db.init_schema()
    meta = train_logistic_matcher(db, truth_csv, output_model)
    console.print_json(data=meta)


@app.command("evaluate")
def cmd_evaluate(
    truth_csv: Path = typer.Option(Path("data/raw/updates/truth_updates.csv"), "--truth"),
    gold_labels: Path = typer.Option(Path("data/labels/extraction_gold.jsonl"), "--gold-labels"),
    enriched_jsonl: Path = typer.Option(Path("outputs/enriched.jsonl"), "--enriched"),
    thresholds: Path = typer.Option(Path("eval/thresholds.json"), "--thresholds"),
    model_path: Path = typer.Option(Path("models/er_model.json"), "--model-path"),
    output_json: Path = typer.Option(Path("eval/latest_report.json"), "--output"),
    database_url: str | None = typer.Option(None, "--database-url"),
) -> None:
    """Run ER, extraction (dev + held-out test), and hybrid search evals; exit 1 on regression."""
    settings = load_settings()
    db = DatabaseManager(database_url or settings.database_url, embedding_dim=settings.embedding_dim)
    db.init_schema()
    if not truth_csv.exists():
        truth_csv = Path("data/raw/truth.csv")
    report, violations = run_full_evaluation(
        settings,
        db,
        truth_csv=truth_csv,
        gold_labels_path=gold_labels,
        enriched_jsonl_path=enriched_jsonl,
        thresholds_path=thresholds,
        model_path=model_path,
        queries_path=Path("eval/search_queries.jsonl"),
    )
    output_json.parent.mkdir(parents=True, exist_ok=True)
    output_json.write_text(json.dumps(report, indent=2), encoding="utf-8")
    console.print_json(data=report)
    if violations:
        console.print("[red]REGRESSION GATE FAILED:[/red]")
        for v in violations:
            console.print(f"  - {v}")
        raise typer.Exit(code=1)
    console.print("[green]REGRESSION GATE PASSED.[/green]")


@app.command("freshness")
def cmd_freshness(database_url: str | None = typer.Option(None, "--database-url")) -> None:
    """Show provider freshness SLAs."""
    settings = load_settings()
    db = DatabaseManager(database_url or settings.database_url, embedding_dim=settings.embedding_dim)
    db.init_schema()
    with db.session() as session:
        reports = compute_provider_freshness(
            session,
            fresh_hours=settings.freshness_fresh_hours,
            stale_hours=settings.freshness_stale_hours,
        )
    table = Table(title="Provider Freshness")
    for col in ("Provider", "Max Date", "Lag (days)", "SLA", "Active", "Deleted", "Quarantined"):
        table.add_column(col)
    for r in reports:
        table.add_row(
            r.provider,
            str(r.max_source_updated_at),
            str(r.lag_days),
            r.sla_status,
            str(r.active_record_count),
            str(r.deleted_record_count),
            str(r.quarantined_record_count),
        )
    console.print(table)


@review_app.command("list")
def cmd_review_list(
    limit: int = typer.Option(25, "--limit"),
    database_url: str | None = typer.Option(None, "--database-url"),
) -> None:
    """List pending human review items and correction proposals."""
    settings = load_settings()
    db = DatabaseManager(database_url or settings.database_url, embedding_dim=settings.embedding_dim)
    db.init_schema()
    console.print_json(data=list_pending_reviews(db, limit=limit))


@review_app.command("approve")
def cmd_review_approve(
    review_id: str,
    reviewer: str = typer.Option("human-reviewer", "--reviewer"),
    note: str = typer.Option("", "--note"),
    database_url: str | None = typer.Option(None, "--database-url"),
) -> None:
    settings = load_settings()
    db = DatabaseManager(database_url or settings.database_url, embedding_dim=settings.embedding_dim)
    db.init_schema()
    res = decide_review_item(db, review_id, decision="approved", reviewer_id=reviewer, note=note)
    console.print_json(data=res)


@review_app.command("reject")
def cmd_review_reject(
    review_id: str,
    reviewer: str = typer.Option("human-reviewer", "--reviewer"),
    note: str = typer.Option("", "--note"),
    database_url: str | None = typer.Option(None, "--database-url"),
) -> None:
    settings = load_settings()
    db = DatabaseManager(database_url or settings.database_url, embedding_dim=settings.embedding_dim)
    db.init_schema()
    res = decide_review_item(db, review_id, decision="rejected", reviewer_id=reviewer, note=note)
    console.print_json(data=res)


@app.command("merge")
def cmd_merge(
    source_person_id: str,
    target_person_id: str,
    actor: str = typer.Option("data-steward", "--actor"),
    reason: str = typer.Option("manual_merge", "--reason"),
    database_url: str | None = typer.Option(None, "--database-url"),
) -> None:
    settings = load_settings()
    db = DatabaseManager(database_url or settings.database_url, embedding_dim=settings.embedding_dim)
    mid = merge_entities(db, source_person_id, target_person_id, actor=actor, reason=reason)
    console.print_json(data={"merge_id": mid, "source": source_person_id, "target": target_person_id})


@app.command("unmerge")
def cmd_unmerge(
    merge_id: str,
    actor: str = typer.Option("data-steward", "--actor"),
    reason: str = typer.Option("revert_wrong_merge", "--reason"),
    database_url: str | None = typer.Option(None, "--database-url"),
) -> None:
    settings = load_settings()
    db = DatabaseManager(database_url or settings.database_url, embedding_dim=settings.embedding_dim)
    res = unmerge_event(db, merge_id, actor=actor, reason=reason)
    console.print_json(data=res)


@app.command("split")
def cmd_split(
    provider: str,
    record_id: str,
    actor: str = typer.Option("data-steward", "--actor"),
    reason: str = typer.Option("wrong_record_link", "--reason"),
    database_url: str | None = typer.Option(None, "--database-url"),
) -> None:
    settings = load_settings()
    db = DatabaseManager(database_url or settings.database_url, embedding_dim=settings.embedding_dim)
    new_pid = split_record_to_new_person(db, provider, record_id, actor=actor, reason=reason)
    console.print_json(data={"new_person_id": new_pid, "provider": provider, "record_id": record_id})


@app.command("mcp")
def cmd_mcp(
    transport: str = typer.Option("stdio", "--transport", help="stdio | streamable-http"),
) -> None:
    """Start the HireSense MCP server."""
    from hiresense.mcp_server.server import build_mcp_server

    server = build_mcp_server()
    if transport == "streamable-http":
        server.run(transport="streamable-http")
    else:
        server.run()
