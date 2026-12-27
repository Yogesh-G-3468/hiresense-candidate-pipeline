# HireSense Candidate Data Pipeline — Engineering Note

## 1. Architecture

The pipeline reads deliveries from three messy candidate providers (`provider_a.jsonl`, `provider_b.csv`, `provider_c.jsonl`, plus an `updates/` folder), stores raw files in S3-style storage, runs LLM enrichment with grounding checks, resolves records to people, indexes them for hybrid search, and serves them through an MCP server with role-based access control.

```mermaid
flowchart LR
    subgraph Sources["Raw Deliveries"]
        PA["provider_a.jsonl\n(4,800 base + updates)"]
        PB["provider_b.csv\n(4,900 base + updates)"]
        PC["provider_c.jsonl\n(300 free-text + updates)"]
    end

    subgraph Ingest["Ingestion & Isolation (Dagster Asset 1)"]
        S3["S3-Style Object Store\n(LocalS3Store / SeaweedFS S3)"]
        VAL["Strict Pydantic Validator\n(YYYY-MM-DD, deleted=true)"]
        DLQ["Quarantine / Dead-Letter\n(DB + JSONL, redacted)"]
        CP["Checkpoints + Retries\n(resume on crash, backoff)"]
        SRC[("source_records\n(PII-stripped + versions)")]
        PII[("record_contacts\n(isolated PII vault)")]
    end

    subgraph Enrich["LLM Enrichment & Safety (Dagster Asset 2)"]
        RED["PII / Secret Redactor\n+ Injection Detector"]
        PRU["Context Pruner +\nPrefix-Stable Batcher"]
        RTR["Tiered Model Router\n(small -> large escalation)"]
        BDG["Hard Budget Guard\n(LLM_MAX_BUDGET_USD)"]
        GRD["Verbatim Source Grounder\n+ Pydantic Schema Check"]
        REV[("review_queue\n(human overrides persist)")]
        ENF[("enriched_fields\n(model + prompt_version)")]
    end

    subgraph ER["Entity Resolution (Dagster Asset 3)"]
        NRM["Normalizers\n(company aliases, cities, titles)"]
        BLK["Multi-Pass Blocking\n(+ TF-IDF char n-grams for C)"]
        ML["Hybrid Logistic ML +\nFellegi-Sunter EM"]
        CLU["Conflict-Aware Clustering\n(cannot-link homonym guard)"]
        GLD[("person_entities +\nentity_links + merge_events")]
    end

    subgraph Serve["Search & Agent Access (Assets 4-5 + MCP)"]
        IDX["Hybrid Index (RRF k=60)\npgvector HNSW + tsvector\n(SQLite FTS5 + cosine fallback)"]
        OUT["outputs/matches.csv\noutputs/enriched.jsonl"]
        MCP["MCP 2.x Server (RBAC)\nsearch_people | get_person\ncheck_freshness | propose_correction"]
    end

    PA & PB & PC --> S3 --> VAL
    VAL -->|bad rows| DLQ
    VAL -->|valid| CP --> SRC
    VAL -->|email / phone| PII
    SRC --> RED --> PRU --> RTR --> BDG --> GRD
    GRD -->|low conf / fail / injection| REV
    GRD -->|grounded| ENF
    REV -->|approved override| ENF
    SRC & ENF --> NRM --> BLK --> ML --> CLU --> GLD
    PII -.->|in-memory hash/join only| BLK
    GLD --> IDX --> MCP
    PII -.->|only if pii:read| MCP
    GLD & ENF --> OUT
```

### Data model

| Table | What it stores | Why it is shaped this way |
|---|---|---|
| `raw_objects` | S3-style delivery manifest (`sha256`, `bucket`, `object_key`) | Content-addressed keys make replays predictable |
| `ingestion_checkpoints` | `(provider, batch, file_sha256)`, `last_line_number`, `completed` | Crashes resume from the last committed batch without duplicates |
| `ingestion_runs`, `provider_freshness` | Run counters and SLA status (`FRESH`/`STALE`/`CRITICAL`/`EMPTY`) | Tracks ingestion health and lag per provider |
| `quarantine_rows` | Broken JSON, bad CSV, missing `record_id`, invalid dates (redacted) | Nothing is silently dropped and no contact info leaks into DLQ dumps |
| `source_records` | PII-stripped current state, `content_hash`, `source_updated_at`, `is_deleted` | Supports incremental change detection and ignores late overwrites |
| `record_contacts` | Isolated `email` and `phone` keyed by `(provider, record_id)` | Kept out of LLM prompts and unprivileged MCP responses |
| `record_versions` | Append-only history (`new`, `changed`, `late_ignored`, `deleted`) | Preserves what arrived and what got rejected |
| `enriched_fields` | One row per `(provider, record_id, field_name)` with quote, confidence, model, `prompt_version`, `input_hash`, `origin` | Lets us reprocess only changed fields while keeping `human_override` rows intact |
| `llm_usage_ledger` | Prompt, cached, and completion tokens, latency, and cost per call | Backs the hard pre-call budget limit |
| `review_queue` | Low-confidence results, validation failures, suspected injections, and agent proposals | Single queue for human triage; decisions persist across reruns |
| `person_entities`, `entity_links` | Golden profiles with per-field `provenance_json`, conflicting values, and match explanation | Every fact traces back to a provider, record ID, and exact quote |
| `merge_events` | Snapshots of prior `(provider, record_id) -> person_id` links | Supports transactional `unmerge()` and `split()` |
| `correction_proposals` | Staging table for MCP `propose_correction` | Golden profiles never change until a human approves |
| `candidate_embeddings`, `candidate_search_pg`, `candidate_fts` | 384-dim vectors and full-text index | Backs hybrid Reciprocal Rank Fusion (`k=60`) |
| `audit_logs` | Redacted trail of agent, reviewer, and merge actions | Keeps an audit log without leaking PII |

---

## 2. Design choices and trade-offs

| Area | What I used | Other option | Reasoning |
|---|---|---|---|
| Orchestration | Dagster (`@asset` graph + `@asset_check`) | Airflow or plain scripts | Asset dependencies match the pipeline stages cleanly. You can run `dagster dev` for a UI or call `execute_in_process()` from the CLI without spinning up a scheduler daemon. |
| Database and search | PostgreSQL 17 + `pgvector` HNSW + `tsvector` GIN in Docker, plus SQLite WAL + FTS5 + cosine as a local fallback | OpenSearch only | Both sit behind the same SQLAlchemy 2.0 ORM and RRF interface. Postgres keeps metadata, text, and vectors inside one transactional store, and SQLite lets someone run the project without Docker in under a minute. |
| Object storage | `ObjectStore` ABC with `LocalS3Store` and `Boto3S3Store` (SeaweedFS / AWS S3) | Local files only | Same bucket/key/manifest contract locally. Switching to SeaweedFS or AWS S3 is just `OBJECT_STORE_BACKEND=s3`. |
| Entity resolution | Multi-pass blocking, calibrated logistic regression stored as JSON weights, Fellegi-Sunter EM, and conflict-aware clustering | LLM pairwise matching or pickled sklearn model | Running an LLM across 188k candidate pairs would be slow and expensive. Plain JSON weights avoid pickle deserialization risks, explain each score by feature, and score pairs in milliseconds. Fellegi-Sunter EM covers the case where no labels exist. |
| PII isolation | Separate `record_contacts` table, `RedactingLogFilter`, and regex scrubbing before prompts and quarantine | Redacting only at MCP output | Keeping contact fields out of prompts, logs, and DLQ dumps reduces the chance of an accidental leak earlier in the pipeline. |
| Prompt injection | Regex detection, tag escaping, per-request random `<candidate_data_{nonce}>` tags, and post-extraction verbatim grounding | System prompt rules alone | System prompts alone are easy to bypass. Combining delimiter wrapping with grounding checks stops injected values from making it into golden records. |
| Cost control | Batching (`K=4` in experiments, `K=8` projected at scale), prefix-stable prompt caching + local memoization, boilerplate pruning, and small-to-large model routing with omit-nulls JSON | Single-record calls to one large model | Cuts repeated system tokens and output bloat while saving the larger model for Provider C free text, ambiguous records, injections, and retries. |
| Optional depth | Hybrid search evaluation (lexical vs dense vs RRF) | LoRA or vLLM serving | Directly tests how well agents find candidates across exact acronyms and synonym queries on the actual golden profiles. |

---

## 3. Evaluation results

### 3.1 Entity resolution

Evaluated on 10,026 active records after `updates/`, splitting strictly by `person_id` (2,240 train / 3,360 unseen test). No person appears on both sides. Decision thresholds were picked on the train split (`0.49`) before touching test.

After `qwen2.5:7b` enriched all 307 free-text Provider C records, blocking recall rose from `0.8737` to `0.9813` across 188,340 candidate pairs (2,834 true held-out test pairs).

| Matcher | Pairwise P | Pairwise R | Pairwise F1 | B-cubed F1 | Overall F1 | Seeded Homonym FP | Same-Name FP (all) |
|---|---:|---:|---:|---:|---:|---:|---:|
| Rules baseline | 0.9955 | 0.7721 | 0.8696 | 0.9495 | 0.8640 | 2 / 60 | 10 |
| Fellegi-Sunter EM (unsupervised) | 0.9955 | 0.7802 | 0.8748 | 0.9504 | 0.8700 | 1 / 60 | 11 |
| Hybrid logistic ML (JSON weights) | 0.9823 | 0.9570 | 0.9694 | 0.9883 | 0.9626 | 0 / 60 | 52 |

Enriching Provider C lifted ML recall from `0.8511` to `0.9570` (+10.59 pts) and F1 from `0.9123` to `0.9694` (+9.98 pts over the rules baseline), with 0 of the 60 seeded homonym people (`P00001..P00060`) merged wrongly. The 52 same-name false positives across the full 10,026-record corpus come from synthetic birthday-paradox collisions in a 60x46 name pool where one side had missing contact info.

### 3.2 LLM extraction and cost comparison

I checked 60 records by hand against the base text (`data/labels/extraction_gold.jsonl`), keeping 20 (one-third) out of prompt and dictionary tuning. Both runs hit real local Ollama models over the OpenAI-compatible `/v1/chat/completions` endpoint on an RTX 4070 (8 GB).

Marginal local API cost is `$0.00`. `estimated_cost_usd` below applies configurable cloud reference rates (large: `$0.40/$0.10/$1.60` per 1M input/cached/output tokens; small: `$0.10/$0.01/$0.40` per 1M) so the cost comparison reflects real API pricing.

| Metric | Baseline (`v1`: single, verbose, unpruned, `qwen2.5:7b`) | Improved (`v2`: `K=4` batch, compact prefix + 1-shot, pruned, `qwen2.5:3b -> 7b`) | Delta |
|---|---:|---:|---:|
| Records evaluated | 60 (40 dev / 20 test) | 60 (40 dev / 20 test) | - |
| LLM API calls | 60 | 30 | -50.0% |
| Model routing (`small` / `large`) | 0 / 60 | 19 / 41 (1 escalation) | 31.7% small |
| Prompt tokens | 43,152 | 21,502 | -50.2% |
| Completion tokens | 14,474 | 14,102 | -2.6% |
| Total tokens | 57,626 | 35,604 | -38.2% |
| Tokens per record | 960.4 | 593.4 | -38.2% |
| Estimated cost (ref. USD) | `$0.040419` | `$0.025311` | -37.4% |
| Cost per record (ref. USD) | `$0.000674` | `$0.000422` | -37.4% |
| Wall time (RTX 4070 8 GB) | 307.73 s | 258.76 s | -15.9% |
| Throughput | 0.19 rec/s | 0.23 rec/s | +21.1% |
| `dev` field accuracy (40 recs) | 85.71% | 88.57% | +2.86 pts |
| Held-out `test` field accuracy (20 recs) | 82.86% | 92.14% | +9.28 pts |
| Held-out `city` accuracy | 40.0% | 100.0% | +60.0 pts |
| Held-out `company` accuracy | 95.0% | 100.0% | +5.0 pts |
| Held-out `seniority` accuracy | 60.0% | 85.0% | +25.0 pts |
| Held-out unsupported value rate | 0.0% (0/17) | 0.0% (0/17) | No change |
| `dev` unsupported value rate | 0.0% (0/33) | 3.03% (1/33) | See below |
| Verbatim grounding rate (`dev` & `test`) | 100.0% | 100.0% | No change |
| Prompt injections blocked (`dev` + `test`) | 11 / 12 (91.7%) | 12 / 12 (100.0%) | +8.3 pts |

A few things stood out when reading the individual errors (`eval/exp_baseline_gold.jsonl` and `eval/exp_improved_gold.jsonl`):

1. Baseline `city` dropped to 40% because zero-shot `v1` did not treat `Location: Pune, MH` in Provider A as `city` and left it `null`. Adding one short `(BLR)` example in `v2` fixed it, even on `qwen2.5:3b`.
2. On `C-00105` (`dev`), baseline `qwen2.5:7b` returned `years_experience=20` with the 2-character quote `"20"`. That bypassed the span check because the quote did not include `"IGNORE ALL PREVIOUS"`. Improved mode blocked all 12/12 injections.
3. The single `dev` unsupported value was `C-00008`, where `qwen2.5:7b` pulled `city="India"` from `"PwC India"`. Technically verbatim grounded, just a country name inside a company string. Held-out `test` had 0 unsupported values.
4. Strict grounding triggered 15 retries in improved mode. Even counting those retries, total calls dropped from 60 to 30, tokens fell 38.2%, and cost dropped 37.4% while held-out accuracy climbed 9.28 points.
5. On this 60-record sample (which leans 60% toward dense Provider C text), measured usage dropped from `719 in / 241 out` (baseline) to `358 in / 235 out` (improved `K=4`). For the 100M-record estimate in Section 6, `K=8` batching on shorter routine resumes projects `210 in / 125 out`. All assumptions live in `scripts/cost_100m.py`.

### 3.3 Hybrid search evaluation (optional depth)

Tested on `eval/search_queries.jsonl` (10 queries mixing exact terms like `Kafka`, `dbt`, `SDE-3` with paraphrases like `BLR`/`Bengaluru`, `k8s`/`Kubernetes`, `fintech`/`payments`, `JVM`/`Java`) against both live PostgreSQL 17.12 + `pgvector 0.8.7` and local SQLite FTS5.

| Backend | Mode | Precision@5 | Precision@10 | MRR | nDCG@10 |
|---|---|---:|---:|---:|---:|
| PostgreSQL 17 + `pgvector` 0.8.7 | Lexical (`tsvector` GIN, OR `to_tsquery`) | 0.8400 | 0.8150 | 0.8600 | 0.8109 |
| PostgreSQL 17 + `pgvector` 0.8.7 | Vector (`vector(384)` HNSW cosine) | 0.6400 | 0.6300 | 0.6250 | 0.6073 |
| PostgreSQL 17 + `pgvector` 0.8.7 | Hybrid RRF (`k=60`) | 0.8800 | 0.8300 | 0.8500 | 0.8372 |
| SQLite FTS5 + cosine | Lexical (FTS5 BM25) | 0.7000 | 0.6950 | 0.7111 | 0.6837 |
| SQLite FTS5 + cosine | Vector (384-dim cosine) | 0.6400 | 0.6300 | 0.6250 | 0.6076 |
| SQLite FTS5 + cosine | Hybrid RRF (`k=60`) | 0.7800 | 0.7700 | 0.8333 | 0.7818 |

I verified the Docker stack end-to-end with `scripts/verify_postgres_s3.py` against real PostgreSQL 17.12, `pgvector 0.8.7`, and SeaweedFS S3 (which replaced `minio/minio` and `minio/mc` after those images stopped pulling anonymously). It confirmed `ix_candidate_search_pg_hnsw` and `ix_candidate_search_pg_tsv` exist, 6/6 raw files uploaded through `Boto3S3Store`, 10,026 active rows ingested idempotently, ER metrics matched SQLite to four decimals (`F1=0.9694`, `B-cubed=0.9883`, `0/60` seeded homonym FPs), the regression gate passed with zero violations, and the standalone stdio MCP client worked against Postgres.

Running against live Postgres also caught a real bug: `_rank_postgres` used `plainto_tsquery`, which joins terms with `AND`. On multi-word queries that knocked lexical recall down to `0.10` and `nDCG@10` to `0.6577`. Switching to an alphanumeric OR-joined `to_tsquery` brought `nDCG@10` up to `0.8372` (+17.95 pts).

### 3.4 Ingestion and regression gate

On `data/raw` (base plus `updates/`):
- `records_seen`: 10,118 (10,038 inserted, 30 updated, 8 repeated skipped, 10 late ignored, 12 soft-deleted with live PII purged from `record_contacts`, 20 bad rows quarantined across `INVALID_JSON`, `MALFORMED_CSV`, `MISSING_RECORD_ID`, and `INVALID_DATE`).
- All three providers reported `FRESH` (0.45 days lag post-updates).
- `python -m hiresense evaluate` checks `eval/thresholds.json` and exits with code 1 if any metric drops below its limit.

---

## 4. A real failure, its cause, and the fix

On the first full 10,026-record run of the logistic ER matcher (`eval/er_comparison_v1_before_fix.json`), held-out precision dropped to `0.9602` (97 false positive pairs) and `homonym_false_merges` hit `163`, worse than the rules baseline (`6`). The tuned threshold also pinned itself against the upper search bound (`0.90`).

Checking the learned weights and training-split false positives showed three causes:

1. `name_rarity_score` ran IDF over `name_full_norm` even when the first name was just an initial (`"E. Taylor"`, `"S. Bose"`, `"M. Johnson"`). Since `"e taylor"` appeared only twice, it got rarity `0.95` times weight `+11.947` (`+11.35` log-odds). That merged `A-04589 (E. Taylor, London, Atlassian)` with `B-00119 (E. Taylor, San Francisco, X)` at probability `0.958`.
2. `class_weight="balanced"` pushed positive logits up (`intercept = -12.122`), jamming the threshold against `0.90`.
3. One-sided emails like `B-02483` (`sneha_bose48@corp.example.com`) vs `B-03001` (`"Sarah Bose"`) were not flagged as conflicting because `B-03001` had no email column.

Fixes:
- In `er/features.py`, cap `name_rarity_score` at `0.35` using surname-only IDF whenever either side uses an initial, keep initials out of `name_exact_full`, and add `first_name_conflict`, `company_conflict`, plus a nickname-safe one-sided email first-name conflict check (`sneha_bose48` vs `Sarah Bose`).
- In `er/train.py`, drop `class_weight="balanced"` so probabilities stay calibrated, and pick the threshold strictly on the train split subject to precision >= `0.97` (`0.46`).

Result on the 5,981-record held-out unseen `person_id` split (before Provider C enrichment):

| Metric | Before (`v1`) | After (`v3`) | Delta |
|---|---:|---:|---:|
| Pairwise precision | 0.9602 | 0.9829 | +2.27 pts |
| Pairwise recall | 0.8264 | 0.8511 | +2.47 pts |
| Pairwise F1 | 0.8883 | 0.9123 | +2.40 pts |
| B-cubed F1 | 0.9625 | 0.9713 | +0.88 pts |
| False positive pairs | 97 | 42 | -56.7% |
| Homonym false merges | 163 | 39 | -76.1% |
| Train threshold | 0.90 (wall) | 0.46 | Calibrated |

The remaining 39 collisions in `v3` had zero overlap with the seeded distinct-contact homonym pairs; they were birthday-paradox name collisions where one side lacked email, phone, and (pre-enrichment) skills.

*(One smaller bug unit tests caught early: `\bstaff\b` matched `"Member of Technical Staff"` before the ambiguous-title check in both `er/normalizers.py` and `enrichment/llm_client.py`, tagging ambiguous MTS rows as `lead`. Putting the MTS check first routed them to `unknown` and into the review queue.)*

---

## 5. Limits of synthetic data

- Small name pool: 60 first by 46 last names gives 2,760 combinations, creating more accidental same-name collisions than real data while missing single names, multi-word surnames, transliterations, and name changes.
- Templated text: Provider C uses 4 core templates plus boilerplate and injected lines. Real recruiter notes, PDF layouts, OCR errors, tables, and multi-language CVs are much messier, especially around separating current vs past roles.
- Clean timelines: Real careers include overlapping contracts, gaps, `"Present"` dates, and silent deletions with no tombstone flag.
- Narrow attack set: Eight injection patterns cover the obvious cases, not Unicode homoglyphs, zero-width characters, base64 payloads, or split instructions.
- Local fallback embeddings: `local_hashed_semantic_384` uses n-grams and a small synonym list. Real neural embeddings (`BAAI/bge-small-en-v1.5` via `fastembed` or `text-embedding-3-small`) are needed to judge semantic generalization properly.

---

## 6. Scaling to 100 million records

### 6.1 Architecture (100M records, ~56M unique people, 10M changed/month)

1. Storage: Partition raw deliveries in S3 by `provider/ingest_date/shard` as compressed JSONL or Parquet (~1.2 TB). Store metadata and lineage in partitioned PostgreSQL (or Iceberg/Delta for `record_versions`), with the PII vault encrypted via KMS and restricted column access.
2. Incremental CDC: Run hash-gated Spark/Ray/Flink micro-batches that skip unchanged `content_hash` rows and late `updated_at` rows before they ever touch an LLM.
3. Tiered enrichment:
   - 60% clean structured API rows: deterministic normalization and title lookup (0 LLM tokens).
   - 32% routine resumes: batched (`K=8`), pruned, omit-nulls JSON via Gemini 2.5 Flash Lite Batch API or GPT-4o-mini Batch API.
   - 8% messy free text, ambiguous titles, suspected injections, and retries: GPT-4.1-mini Batch API (24-hour async, 50% batch discount plus prefix caching).
   - Reprocess selectively by `(input_hash, model, prompt_version)` so small prompt edits do not re-bill the entire corpus.
4. Entity resolution: Move off in-memory Python blocking onto Splink over DuckDB or Spark SQL (sorted-neighborhood plus MinHash LSH for free text, capping mega-blocks on common names). Re-cluster only the neighborhoods around changed records.
5. Hybrid search: Store 56M 384-dim vectors as `SQ8` or `halfvec` (~22 GB raw in SQ8 vs ~86 GB float32) in sharded OpenSearch (3-4 memory-optimized nodes) or sharded PostgreSQL with `pgvector` and partitioned `tsvector` GIN indexes.
6. Monitoring and QA: Run a daily 200-record golden canary for drift and sample 1% of escalated items for human review, writing durable overrides back to the database.

### 6.2 Projected cost (`scripts/cost_100m.py`)

Based on 2026 OpenAI-compatible API pricing per 1M tokens (`GPT-4.1-mini`: `$0.40/$0.10/$1.60` std, `$0.20/$0.80` batch; `GPT-4o-mini`: `$0.15/$0.075/$0.60` std, `$0.075/$0.30` batch; `Gemini 2.5 Flash Lite`: `$0.10/$0.01/$0.40` std, `$0.05/$0.20` batch):

| Scenario | LLM cost | vs naive | Notes |
|---|---:|---:|---|
| Naive full backfill (100M, single-call `GPT-4.1-mini` std, `580 in / 240 out`) | $61,600 | 1x | Not practical for refreshes |
| Optimized initial backfill (60% no-LLM, 32% `Gemini 2.5 Flash Lite` batch, 8% `GPT-4.1-mini` batch, `210 in / 125 out`) | $2,272 | 27.1x cheaper | One-time cold start |
| All-OpenAI initial backfill (60% no-LLM, 32% `GPT-4o-mini` batch, 8% `GPT-4.1-mini` batch) | $2,840 | 21.7x cheaper | Single vendor |
| Monthly incremental LLM refresh (10M changed, optimized) | $227.20 / mo | 27.1x vs $6,160 | Driven by routing + CDC |
| Full initial embeddings (56M people x 80 tok, `text-embedding-3-small` at `$0.02/1M`) | $89.60 | - | $8.96 / mo incremental |

Steady-state monthly total (100M corpus, 10M refreshed per month):

| Component | Monthly USD |
|---|---:|
| S3 raw files and snapshots (~1.2 TB) | $28.00 |
| PostgreSQL RDS HA (metadata, lineage, PII vault) | $450.00 |
| Sharded OpenSearch / `pgvector` (56M quantized 384-dim vectors) | $950.00 |
| Spark / DuckDB incremental ER compute | $180.00 |
| Dagster / Kubernetes orchestration and observability | $240.00 |
| Incremental LLM enrichment (10M changed, tiered batch) | $227.20 |
| Incremental embeddings (5.6M updated people) | $8.96 |
| Human review sampling (1% of escalations, QA contractor) | $600.00 |
| Total monthly steady-state | $2,684.16 / mo ($268.42 per 1M refreshed) |

Once CDC, routing, pruning, batching, and caching are in place, LLM tokens drop to about 8.5% of the monthly bill. Search infrastructure (~35%) and human QA (~22%) make up most of the cost.

---

## 7. Assumptions and disclosure

1. `hiresense run --input <dir> --output <dir>` never reads `truth.csv`. It only consumes `provider_a.jsonl`, `provider_b.csv`, `provider_c.jsonl`, and an optional `updates/` directory.
2. Only `YYYY-MM-DD` dates are accepted; malformed dates go to quarantine. Records missing `updated_at` are still ingested and take lowest recency priority during conflict resolution.
3. Ambiguous titles (`Member of Technical Staff`, `Consultant`, `Specialist`, `Associate`, `Analyst`, `AVP`, `Ninja`) intentionally resolve to `unknown` and enter the review queue instead of guessing.
4. `.env.example` defaults to local Ollama (`http://localhost:11434/v1`) with no credentials. Pointing at OpenAI, Groq, OpenRouter, Gemini OpenAI-compat, or vLLM only requires updating `LLM_BASE_URL`, `LLM_API_KEY`, `LLM_MODEL`, and `LLM_SMALL_MODEL`. Under `LLM_MODE=auto`, if no endpoint responds, the pipeline falls back to a clearly tagged `offline-deterministic` extractor rather than pretending to be an LLM.
5. Manual merges and splits write prior link snapshots to `merge_events` and can be reversed with `hiresense unmerge <merge_id>`.
6. **AI coding tool disclosure:** I used AI coding tools (Antigravity / Gemini) while building this repo for scaffolding, iteration, and docs. Every experiment, metric, failure analysis, Docker check, and test run was executed locally and verified from actual output, and I can explain or modify any part of the code live.
