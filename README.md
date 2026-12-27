# HireSense — Candidate Data Intelligence Pipeline

Production-grade Python pipeline turning messy multi-provider candidate records (`provider_a.jsonl`, `provider_b.csv`, `provider_c.jsonl`, plus `updates/`) into **trusted, provenance-traced, searchable golden profiles** ready for AI agents via **MCP**.

> **Highlights:** Zero hardcoded credentials • Dagster asset graph • Incremental checkpointed ingestion + dead-letter quarantine + freshness SLAs • S3-compatible raw storage + PostgreSQL/`pgvector` HNSW + SQLite FTS5 zero-Docker mode • PII redaction & prompt-injection defense • Verbatim source grounding • Hard USD spending cap • 4-technique LLM cost optimization • Fellegi-Sunter & transparent JSON Logistic ML entity resolution (beats rules baseline, reversible merges) • Least-privilege RBAC MCP server + independent `stdio` client demo • Regression-gated evaluation suite • 26 automated tests.

---

## Quick Start (~5–10 minutes, zero credentials)

### 1. Install
```bash
python -m venv .venv
# Windows PowerShell:
.venv\Scripts\Activate.ps1
# macOS / Linux:
# source .venv/bin/activate

pip install -e ".[all]"
cp .env.example .env
```

### 2. Generate repeatable synthetic dataset (~10,000 base records + `updates/` + `truth.csv`)
```bash
python -m hiresense generate-data --output data/raw --seed 42
```

### 3. Run the entire pipeline with **one command**
Accepts any input folder matching the assignment format (`provider_a.jsonl`, `provider_b.csv`, `provider_c.jsonl`, optional `updates/`) and writes the two required submission outputs:
- `outputs/matches.csv` (`provider,record_id,person_id`)
- `outputs/enriched.jsonl` (per-field `value`, verbatim `source_text`, `confidence`, `model`, `prompt_version`; `seniority ∈ {junior, mid, senior, lead, unknown}`)

```bash
# Default (uses local Ollama / configured OpenAI-compatible API if reachable, else offline fallback):
python -m hiresense run --input data/raw --output outputs/

# Strict OpenAI-compatible API (reviewers can plug in ANY key/endpoint for unseen data):
LLM_MODE=openai \
LLM_BASE_URL=https://api.openai.com/v1 \
LLM_API_KEY=$YOUR_KEY \
LLM_MODEL=gpt-4.1-mini \
LLM_SMALL_MODEL=gpt-4o-mini \
python -m hiresense run --input /path/to/unseen_data --output outputs/

# Pure offline smoke run (no GPU / no network / no credentials):
python -m hiresense run --input data/raw --output outputs/ --llm-mode offline
```

### 4. Production PostgreSQL 17 + `pgvector` + SeaweedFS S3 via Docker Compose
```bash
docker compose up -d --wait
DATABASE_URL=postgresql+psycopg://hiresense:hiresense@localhost:5432/hiresense \
OBJECT_STORE_BACKEND=s3 \
S3_ENDPOINT_URL=http://localhost:9000 \
S3_ACCESS_KEY_ID=any \
S3_SECRET_ACCESS_KEY=any \
python -m hiresense run --input data/raw --output outputs/
```
*(Uses Apache 2.0 `chrislusf/seaweedfs:latest` because `minio/minio` and `minio/mc` images were removed from anonymous Docker Hub/Quay pulls. Verified end-to-end via `python scripts/verify_postgres_s3.py`.)*

---

## Testing & Evaluation (Regression Gate)

```bash
# Run all 26 automated tests (reruns, checkpoint recovery, retries, updates, safety,
# budget caps, selective reprocessing, human review survival, ER, reversible merges, MCP RBAC):
pytest

# Run full evaluation suite (ER vs truth.csv, extraction dev vs held-out test, hybrid search RRF).
# Exits with code 1 if ANY metric falls below eval/thresholds.json:
python -m hiresense evaluate

# Re-train the transparent JSON ER model (strictly grouped by person_id, 40% train / 60% unseen test):
python -m hiresense train-er --truth data/raw/truth.csv --output models/er_model.json

# Lint check:
ruff check src tests scripts
```

---

## Agent Access (MCP Server & Independent Client)

The official MCP 2.x server (`hiresense.mcp_server.server`) exposes four tools:
- `search_people` — hybrid BM25 + dense vector **Reciprocal Rank Fusion (RRF, k=60)** search with structured filters and per-fact provenance. Contact details hidden unless caller has `pii:read`.
- `get_person` — full golden profile with exact source quote, provider, `updated_at`, model, prompt version, conflicting sources, and match explanation.
- `check_freshness` — per-provider staleness hours, lag days, SLA status (`FRESH` / `STALE` / `CRITICAL`), active/deleted/quarantined counts.
- `propose_correction` — queues a correction proposal for **human approval**; never mutates `person_entities` directly.

```bash
# Run independent stdio subprocess MCP client demo (public vs hr_admin + approval-gated correction):
python scripts/demo_mcp_client.py

# Human reviewer CLI (approved overrides persist in DB and survive reprocessing):
python -m hiresense review list
python -m hiresense review approve <review_id> --reviewer alice --note "verified"

# Reversible entity merges & splits:
python -m hiresense merge <source_person_id> <target_person_id> --reason "duplicate"
python -m hiresense unmerge <merge_id> --reason "revert wrong merge"
python -m hiresense split <provider> <record_id> --reason "wrong link"

# Check provider freshness SLAs:
python -m hiresense freshness

# Optional: inspect Dagster asset graph UI:
dagster dev -m hiresense.orchestration.dagster_pipeline
```

---

## Repository Structure

```
src/hiresense/
├── config.py                  # Env-driven Pydantic Settings (zero secrets)
├── schemas.py                 # Raw, enriched, output & freshness contracts
├── cli.py                     # Unified Typer CLI (`hiresense run`, `evaluate`, `review`, `mcp`, ...)
├── review.py                  # Human review & correction-proposal approval workflow
├── data_gen/generator.py      # Repeatable ~10k-record + updates/ + truth.csv generator
├── storage/                   # ObjectStore (local S3 & boto3 SeaweedFS/AWS S3) + SQLAlchemy PG/SQLite ORM
├── ingestion/                 # Strict validators, backoff retries, checkpoints, quarantine, freshness
├── safety/                    # PII/secret redactor + logging Filter + prompt-injection defense
├── enrichment/                # Budget guard, context pruner, versioned prompts, grounding validator, batch/route pipeline
├── er/                        # Normalizers, multi-pass blocking, TF-rarity features, Rules/Fellegi-Sunter/ML, reversible merges
├── search/                    # Embeddings (OpenAI/FastEmbed/local 384-dim) + pgvector/FTS5 hybrid RRF
├── orchestration/             # Dagster @asset graph + @asset_check contract verifier
├── mcp_server/                # Official MCP 2.x server + constant-time RBAC auth
└── evaluation/                # ER P/R/F1/B-cubed, extraction dev/test/grounding, hybrid search, regression gate
data/labels/extraction_gold.jsonl  # 60 hand-verified records (40 dev / 20 held-out test)
models/er_model.json               # Transparent JSON-serialized ER model weights (no pickle)
eval/thresholds.json               # Regression-gate quality limits
scripts/                           # generate_data.py, run_experiments.py, demo_mcp_client.py, build_gold_labels.py
tests/                             # 26 automated tests
docs/ENGINEERING_NOTE.md           # Full architecture, eval results, failure story, 100M-record cost design
```

See [docs/ENGINEERING_NOTE.md](docs/ENGINEERING_NOTE.md) for the complete architecture, measured evaluation tables, baseline-vs-improved LLM comparison, failure root-cause analysis, synthetic data limits, **100M-record refresh design & projected cost**, assumptions, and AI coding tool disclosure.
