# HireSense Candidate Data Intelligence Pipeline — Engineering Note

## 1. Architecture Overview

The pipeline transforms messy, multi-provider candidate records (`provider_a.jsonl`, `provider_b.csv`, `provider_c.jsonl`, and incremental `updates/` deliveries) into **trusted, provenance-traced, searchable golden person profiles** exposed to AI agents via an RBAC-protected **MCP server**.

```mermaid
flowchart LR
    subgraph Sources["Raw Deliveries"]
        PA["provider_a.jsonl\n(4,800 base + updates)"]
        PB["provider_b.csv\n(4,900 base + updates)"]
        PC["provider_c.jsonl\n(300 free-text + updates)"]
    end

    subgraph Ingest["Ingestion & Isolation (Dagster Asset 1)"]
        S3["S3-Style Object Store\n(LocalS3Store / MinIO Boto3)"]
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
        REV[("review_queue\n(human overrides survive!)")]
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

### Core Data Model

| Table | Purpose | Key Design Guarantee |
|---|---|---|
| `raw_objects` | S3-style immutable delivery manifest (`sha256`, `bucket`, `object_key`) | Content-addressed replayability |
| `ingestion_checkpoints` | `(provider, batch, file_sha256)` → `last_line_number`, `completed` | Crash recovery with zero duplicates |
| `ingestion_runs`, `provider_freshness` | Per-run counters & SLA status (`FRESH`/`STALE`/`CRITICAL`/`EMPTY`) | Operational observability |
| `quarantine_rows` | Corrupt JSON, broken CSV, missing `record_id`, invalid dates (redacted) | Zero silent drops, zero PII leaks |
| `source_records` | PII-stripped current record state, `content_hash`, `source_updated_at`, `is_deleted` | Incremental CDC & late-record guard |
| `record_contacts` | Isolated `email` and `phone` keyed by `(provider, record_id)` | Never joined into LLM prompts or unprivileged MCP calls |
| `record_versions` | Append-only history (`new`, `changed`, `late_ignored`, `deleted`) | Full temporal auditability |
| `enriched_fields` | One row per `(provider, record_id, field_name)` with `source_text_quote`, `confidence`, `model`, `prompt_version`, `input_hash`, `origin` | Field-level lineage, selective reprocessing & `human_override` precedence |
| `llm_usage_ledger` | Tokens (prompt/cached/completion), latency, cost per call | Hard pre-call budget cap enforcement |
| `review_queue` | Low-confidence, validation failures, suspected injections, and agent proposals | Human decisions survive reprocessing |
| `person_entities`, `entity_links` | Golden profiles with per-field `provenance_json` + conflict list + match explanation | Every fact traces to source + exact quote |
| `merge_events` | Snapshots of prior `(provider, record_id) -> person_id` links | Transactional `unmerge()` and `split()` |
| `correction_proposals` | MCP `propose_correction` staging table | Never mutates golden entities before human approval |
| `candidate_embeddings` / `candidate_search_pg` / `candidate_fts` | 384-dim vectors + full-text index | Hybrid Reciprocal Rank Fusion (RRF, `k=60`) |
| `audit_logs` | Redacted audit trail of agent, reviewer, and merge actions | Compliance & forensic safety |

---

## 2. Key Architectural Choices & Trade-offs

| Decision | Choice | Alternative Considered | Rationale / Trade-off |
|---|---|---|---|
| **Orchestration** | **Dagster** (`@asset` graph + `@asset_check`) | Airflow / plain scripts | Asset lineage maps directly to bronze → enriched → golden → index → outputs; runs cleanly via `dagster dev` UI *and* `execute_in_process()` on Windows/Linux with zero scheduler daemon overhead. |
| **Database & Search** | **Dual backend**: PostgreSQL 17 + `pgvector` HNSW + `tsvector` GIN (Docker Compose) **and** SQLite WAL + FTS5 + cosine fallback | OpenSearch only | Same SQLAlchemy 2.0 ORM and RRF query contract. Production deployments get single-DB ACID consistency (`pgvector` + GIN); reviewers without Docker run the entire pipeline in <1 minute with zero setup. |
| **Object Storage** | **`ObjectStore` ABC**: `LocalS3Store` + `Boto3S3Store` (SeaweedFS / AWS S3) | Local files only | Exact S3 key/manifest semantics locally, one env var (`OBJECT_STORE_BACKEND=s3`) switches to SeaweedFS or AWS S3. |
| **Entity Resolution** | **Multi-pass blocking + calibrated Logistic Regression (JSON weights) + Fellegi-Sunter EM + conflict-aware clustering** | Pure LLM pairwise matching / pickle sklearn model | LLM ER over 178k candidate pairs would be slow and costly. Pure JSON weights eliminate pickle deserialization risk, give per-feature score explanations, and work in milliseconds. Fellegi-Sunter EM handles unlabeled deployments out of the box. |
| **PII Isolation** | Separate `record_contacts` table + `RedactingLogFilter` + regex scrubbing before prompts/quarantine | Redacting only at MCP output | Defense in depth: contact details never enter LLM prompts, quarantine dumps, logs, or audit tables. |
| **Safety against Prompt Injection** | Regex detection + XML tag neutralization + per-request random nonce `<candidate_data_{nonce}>` + post-extraction verbatim grounding check | System prompt instruction alone | Instructions alone fail on adaptive attacks; pairing delimiter isolation with deterministic grounding + injection-span blocking prevents poisoned values from reaching golden records. |
| **Cost Control** | **4 techniques**: (1) batching (`K=5`), (2) prefix-stable prompt caching + local memoization cache, (3) boilerplate context pruning, (4) tiered small→large model routing + compact omit-nulls JSON | Single-record large model calls | Slashes both input and output tokens while reserving the capable model for unstructured Provider C, ambiguous records, injections, and validation retries. |
| **Optional Depth (Section 07)** | **Hybrid Search Evaluation** (BM25 lexical vs dense 384-dim cosine vs Hybrid RRF) | LoRA / vLLM serving | Directly validates retrieval quality for the agent's primary entry point across acronym/exact and synonym queries on our real golden profiles. |

---

## 3. Evaluation Results

### 3.1 Entity Resolution (10,026 active records post-updates, 40% train / 60% unseen `person_id` test split)

> **Data-leakage hygiene:** Training splits strictly by `person_id` (`2,240` train people / `3,360` unseen test people). Thresholds are tuned strictly on the train split (`0.49`) before touching the held-out test set.

Post-enrichment (after all 307 free-text Provider C records were extracted by `qwen2.5:7b`), blocking recall reached **`0.9813`** (up from `0.8737` pre-enrichment) across `188,340` candidate pairs (`2,834` true held-out test pairs):

| Matcher | Pairwise P | Pairwise R | Pairwise F1 | B-cubed F1 | Overall F1 | Seeded Homonym FP | Same-Name FP (all) |
|---|---:|---:|---:|---:|---:|---:|---:|
| Rules Baseline | 0.9955 | 0.7721 | 0.8696 | 0.9495 | 0.8640 | 2 / 60 | 10 |
| Fellegi-Sunter EM (unsupervised, 0 labels) | 0.9955 | 0.7802 | 0.8748 | 0.9504 | 0.8700 | 1 / 60 | 11 |
| **Hybrid Logistic ML (JSON weights)** | **0.9823** | **0.9570** | **0.9694** | **0.9883** | **0.9626** | **0 / 60** | 52 |

*Key insight:* Turning unstructured Provider C notes into grounded structured fields boosted Hybrid ML recall by **+10.59 pts** (`0.8511 → 0.9570`) and F1 by **+5.71 pts** (`0.9123 → 0.9694`, **+9.98 pts** above the deterministic Rules baseline), while keeping **0 / 60** seeded homonym collisions (`P00001..P00060`) falsely merged. (The 52 same-name FPs across the full 10,026 corpus are synthetic birthday-paradox collisions from a 60×46 name pool where one side had missing contact info.)

### 3.2 LLM Extraction & Cost Comparison (60 hand-verified gold records: 40 `dev` / 20 held-out `test`)

All 60 labels were verified line-by-line against base record text (`data/labels/extraction_gold.jsonl`), keeping one-third (`20` records) strictly out of prompt and dictionary tuning. Both runs execute against real local Ollama models over the OpenAI-compatible `/v1/chat/completions` API (`RTX 4070 8GB`).

> **Pricing note:** Marginal local Ollama API cost is `$0.00`. `estimated_cost_usd` applies configurable cloud reference rates (`large`: `$0.40/$0.10/$1.60` per 1M input/cached/output; `small`: `$0.10/$0.01/$0.40` per 1M) so cost comparisons reflect real API economics.

| Metric | Baseline (`v1`: single, verbose, unpruned, `qwen2.5:7b`) | Improved (`v2`: `K=4` batch, compact prefix + 1-shot, pruned, `qwen2.5:3b -> 7b`) | Delta |
|---|---:|---:|---:|
| Records Evaluated | 60 (40 dev / 20 test) | 60 (40 dev / 20 test) | — |
| LLM API Calls | 60 | **30** | **-50.0%** |
| Model Routing Split (`small` / `large`) | 0 / 60 | **19 / 41** (1 escalation) | 31.7% routed small |
| Prompt Tokens | 43,152 | **21,502** | **-50.2%** |
| Completion Tokens | 14,474 | **14,102** | **-2.6%** |
| Total Tokens | 57,626 | **35,604** | **-38.2%** |
| Tokens / Record | 960.4 | **593.4** | **-38.2%** |
| Estimated Cost (ref. USD) | `$0.040419` | **`$0.025311`** | **-37.4%** |
| Cost / Record (ref. USD) | `$0.000674` | **`$0.000422`** | **-37.4%** |
| Wall Time (RTX 4070 8GB) | 307.73 s | **258.76 s** | **-15.9%** |
| Throughput | 0.19 rec/s | **0.23 rec/s** | **+21.1%** |
| `dev` Field Accuracy (40 records) | 85.71% | **88.57%** | **+2.86 pts** |
| **Held-out `test` Field Accuracy (20 records)** | **82.86%** | **92.14%** | **+9.28 pts** |
| Held-out `city` Accuracy | 40.0% | **100.0%** | **+60.0 pts** |
| Held-out `company` Accuracy | 95.0% | **100.0%** | **+5.0 pts** |
| Held-out `seniority` Accuracy | 60.0% | **85.0%** | **+25.0 pts** |
| Held-out Unsupported Value Rate | 0.0% (0/17) | **0.0% (0/17)** | Zero hallucinations |
| `dev` Unsupported Value Rate | 0.0% (0/33) | 3.03% (1/33) | See note below |
| Verbatim Grounding Rate (`dev` & `test`) | 100.0% | **100.0%** | Fully grounded |
| Prompt Injections Blocked (`dev` + `test`) | 11 / 12 (91.7%) | **12 / 12 (100.0%)** | **+8.3 pts** |

*Notable qualitative findings from inspecting individual errors (`eval/exp_baseline_gold.jsonl`, `eval/exp_improved_gold.jsonl`):*
1. **Why baseline `city` scored 40% vs improved 100%:** Zero-shot `v1` treated `Location: Pune, MH` in Provider A as distinct from `city` and emitted `null`; the single compact 1-shot example in `v2` (`(BLR)`) resolved the ambiguity even on the smaller `qwen2.5:3b` model.
2. **Baseline injection leak (`C-00105`, `dev`):** Baseline `qwen2.5:7b` emitted `years_experience=20` with the bare 2-character quote `"20"` — which bypassed the quote-keyword span check because `"20"` excluded `"IGNORE ALL PREVIOUS"`. Improved blocked 12/12 (100%).
3. **Single `dev` unsupported value (`C-00008`):** Improved `qwen2.5:7b` extracted `city="India"` from `source_text="PwC India"` (verbatim grounded, yet a country token inside a company name rather than a city). Held-out `test` achieved **0.0%** unsupported values.
4. **Retries tradeoff (`retries=15`):** Strict grounding caught subtle quote-format mismatches and forced retries; even *including* all 15 retry calls, improved mode still cut total calls in half (`60 → 30`), tokens by `38.2%`, and reference cost by `37.4%` while beating baseline held-out accuracy by `+9.28 pts`.
5. **Measured-to-100M transparency:** On this 60-record sample (skewed 60% toward dense Provider C free text), measured tokens/record dropped from `719 in / 241 out` (baseline) to `358 in / 235 out` (improved `K=4`). In our 100M-record model (Section 6), `K=8` batching on shorter routine resumes projects `210 in / 125 out` (and we report `cost_100m.py` explicitly so every assumption is auditable).

### 3.3 Optional Depth: Hybrid Search Evaluation (post-enrichment golden profiles)

Evaluated with `eval/search_queries.jsonl` (10 queries mixing exact acronyms like `Kafka`, `dbt`, `SDE-3` with synonym phrasing like `BLR↔Bengaluru`, `k8s↔Kubernetes`, `fintech↔payments`, `JVM↔Java`) across **both** live **PostgreSQL 17.12 + `pgvector 0.8.7` HNSW + `tsvector` GIN** and local **SQLite FTS5 + cosine**:

| Backend | Retrieval Mode | Precision@5 | Precision@10 | MRR | nDCG@10 |
|---|---|---:|---:|---:|---:|
| **PostgreSQL 17 + `pgvector` 0.8.7** | Lexical only (`tsvector` GIN, OR `to_tsquery`) | 0.8400 | 0.8150 | **0.8600** | 0.8109 |
| **PostgreSQL 17 + `pgvector` 0.8.7** | Vector only (`vector(384)` HNSW cosine) | 0.6400 | 0.6300 | 0.6250 | 0.6073 |
| **PostgreSQL 17 + `pgvector` 0.8.7** | **Hybrid RRF (`k=60`)** | **0.8800** | **0.8300** | 0.8500 | **0.8372** |
| SQLite FTS5 + cosine | Lexical only (FTS5 BM25) | 0.7000 | 0.6950 | 0.7111 | 0.6837 |
| SQLite FTS5 + cosine | Vector only (384-dim cosine) | 0.6400 | 0.6300 | 0.6250 | 0.6076 |
| SQLite FTS5 + cosine | **Hybrid RRF (`k=60`)** | **0.7800** | **0.7700** | **0.8333** | **0.7818** |

*Live Docker verification (`scripts/verify_postgres_s3.py`):* Running against real PostgreSQL 17.12 + `pgvector 0.8.7` + Apache 2.0 **SeaweedFS S3** (`boto3` `Boto3S3Store`, replacing the removed `minio/minio` & `minio/mc` images) verified `ix_candidate_search_pg_hnsw` and `ix_candidate_search_pg_tsv` creation, 6/6 raw S3 object uploads, 10,026 active rows ingested idempotently (0 inserts/updates on rerun), identical ER metrics (`F1=0.9694`, `B-cubed=0.9883`, `0/60` seeded homonym FPs), passing regression gate (`violations: []`), and full `stdio` MCP client round-trip against Postgres. Testing live Postgres also caught a real bug: `plainto_tsquery` joins tokens with `AND` (yielding `nDCG@10 = 0.6577`, lexical `0.10`); switching to safe alphanumeric OR-joined `to_tsquery` jumped `nDCG@10` from **`0.6577 → 0.8372`** (**+17.95 pts**!).

### 3.4 Ingestion, Updates & Regression Gate

On `data/raw` (base + `updates/`):
- `records_seen`: **10,118** (`10,038` inserted, `30` updated, `8` repeated skipped, `10` late ignored, `12` soft-deleted with live PII purged from `record_contacts`, `20` broken rows quarantined across `INVALID_JSON`, `MALFORMED_CSV`, `MISSING_RECORD_ID`, `INVALID_DATE`).
- Provider freshness SLAs (`provider_a`, `provider_b`, `provider_c`): all `FRESH` (`0.45` days lag post-updates).
- Regression gate (`python -m hiresense evaluate`) verifies all thresholds in `eval/thresholds.json` and exits with code `1` on any violation.

---

## 4. Meaningful Failure Story: Root Cause, Fix & Measured Impact

### Failure: Initial-Only Name Rarity Explosion & Uncalibrated Balanced Weights in Entity Resolution

- **Symptom:** On the first full 10,026-record run of our Logistic ML matcher (`eval/er_comparison_v1_before_fix.json`), held-out precision dropped to **0.9602** (`97` false positive pairs) and `homonym_false_merges` spiked to **163** — worse than the deterministic rules baseline (`6`). The decision threshold also slammed against the upper tuning wall (`0.90`).
- **Diagnosis (on train split only):** Inspecting the learned weights and false positives revealed two compounding bugs:
  1. `name_rarity_score` computed inverse document frequency on `name_full_norm` even when the first name was just an initial (e.g., `"E. Taylor"`, `"S. Bose"`, `"M. Johnson"`). Because `"e taylor"` appeared only twice in the corpus, the IDF feature assigned it rarity `0.95` × weight `+11.947` = **`+11.35` log-odds**, causing `A-04589 (E. Taylor, London, Atlassian)` to falsely merge with `B-00119 (E. Taylor, San Francisco, X)` at probability `0.958`!
  2. `class_weight="balanced"` artificially inflated positive log-odds (`intercept = -12.122`), forcing the threshold to its maximum ceiling.
  3. One-sided emails (e.g. `B-02483` with `sneha_bose48@corp.example.com` vs `B-03001` `"Sarah Bose"`) were treated as non-conflicting because `B-03001` lacked an email column.
- **Fixes Applied:**
  1. In `er/features.py`: capped `name_rarity_score` strictly at `0.35` using surname-only IDF when either side uses an initial, excluded initials from `name_exact_full`, and added `first_name_conflict`, `company_conflict`, and a nickname-safe one-sided email first-name conflict check (`sneha_bose48` ≠ `Sarah Bose`).
  2. In `er/train.py`: removed `class_weight="balanced"` so probabilities are properly calibrated, and selected the precision-constrained (`>= 0.97`) F1 threshold strictly on the train split (`0.46`).
- **Measured Impact (held-out unseen `person_id` split, `5,981` records):**

| Metric | Before Fix (`v1`) | After Fix (`v3`) | Delta |
|---|---:|---:|---:|
| Pairwise Precision | 0.9602 | **0.9829** | **+2.27 pts** |
| Pairwise Recall | 0.8264 | **0.8511** | **+2.47 pts** |
| Pairwise F1 | 0.8883 | **0.9123** | **+2.40 pts** |
| B-cubed F1 | 0.9625 | **0.9713** | **+0.88 pts** |
| False Positive Pairs | 97 | **42** | **-56.7%** |
| Homonym False Merges | 163 | **39** | **-76.1%** |
| Train Calibrated Threshold | 0.90 (wall) | **0.46** | Calibrated |

*(A secondary real bug caught by unit tests: `\bstaff\b` matched `"Member of Technical Staff"` before the ambiguous-title rule in both `er/normalizers.py` and `enrichment/llm_client.py`, mislabeling ambiguous MTS records as `lead`. Reordering the check routed ambiguous MTS records cleanly to `unknown` + human review.)*

*(Note on remaining 39 collisions in `v3`: inspecting them showed zero leakage of our seeded homonym pairs with distinct emails/phones; they are synthetic birthday-paradox collisions from a 60×46 name pool where one side had missing contact info and missing skills before enrichment.)*

---

## 5. Limits of Synthetic Data

1. **Name/skill entropy:** 60 first × 46 last names yields only 2,760 base combinations, creating more identical-name birthday-paradox collisions than real populations while under-representing culturally diverse naming patterns (single names, multi-word surnames, transliterations, maiden-name changes).
2. **Templated prose:** Provider C uses 4 base narrative patterns plus boilerplate and injected strings; real recruiter notes, PDF resume layouts, OCR noise, tables, and multi-language CVs introduce far messier extraction errors (multi-role timelines where distinguishing *current* vs *past* employer is critical).
3. **Simulated temporal drift:** Real career histories include overlapping contracts, sabbaticals, ambiguous `"Present"` dates, and silent deletions without tombstones.
4. **Adversarial diversity:** Prompt injections here cover 8 attack families; real adversaries use indirect encodings (Unicode homoglyphs, zero-width chars, base64, multi-turn payload splitting).
5. **Embedding realism:** The zero-download `local_hashed_semantic_384` fallback relies on n-grams + a compact synonym map; real neural embeddings (`BAAI/bge-small-en-v1.5` via `fastembed` or `text-embedding-3-small`) are required to measure true semantic generalization on unseen phrasing.

---

## 6. Design & Projected Cost for Refreshing 100 Million Records

### 6.1 Scale Architecture (100M records → ~56M unique people, 10M changed/month = 10% churn)

1. **Storage & Lakehouse:** Raw immutable deliveries partitioned by `provider/ingest_date/shard` in S3 (Parquet/compressed JSONL, ~1.2 TB total). Metadata & temporal ledger in partitioned PostgreSQL (or Iceberg/Delta Lake for `record_versions` & historical snapshots) with isolated PII vault encrypted via KMS + column-level access policies.
2. **Incremental CDC & Ingestion:** Hash-gated Spark/Ray/Flink micro-batches reject identical `content_hash` rows and late `updated_at` rows before touching enrichment. Only new/changed rows enter the enrichment queue.
3. **Tiered Enrichment:**
   - **60% clean structured** records (API feeds with populated schema columns): deterministic normalizers + title taxonomy lookup (**0 LLM tokens**).
   - **32% semi-structured / routine resumes**: batched (`K=8`), boilerplate-pruned, compact omit-nulls JSON through a small model (**Gemini 2.5 Flash Lite Batch API** or **GPT-4o-mini Batch API**).
   - **8% messy free-text / ambiguous titles / suspected injections / low-confidence retries**: escalated to **GPT-4.1-mini Batch API** (24h async SLA, 50% batch discount + prefix caching).
   - Selective field reprocessing keys every output on `(input_hash, model, prompt_version)` so prompt tweaks never trigger a full 100M-record re-bill.
4. **Entity Resolution at 100M Scale:** Replace in-memory Python blocking with **Splink on DuckDB/Spark SQL** (sorted-neighborhood + MinHash LSH on char n-grams for free-text records, strict mega-block capping on common names) and incremental neighborhood re-clustering around changed records rather than global recomputation.
5. **Hybrid Search at 56M Unique Vectors:** 384-dim `float16` / binary-quantized or scalar-quantized (`SQ8`) HNSW index (~22 GB raw vector RAM in SQ8 vs ~86 GB float32) sharded across **OpenSearch** (3–4 memory-optimized nodes) or **sharded PostgreSQL + `pgvector`** (`halfvec` + HNSW + partitioned `tsvector` GIN).
6. **Observability & Human Review:** Automated golden-set drift monitoring (daily 200-record canary) + sampled QA review (1% of escalated anomalies) with durable override tables.

### 6.2 Verified Unit Economics (`scripts/cost_100m.py`)

Using verified 2026 OpenAI-compatible API pricing (`GPT-4.1-mini`: `$0.40/$0.10/$1.60` std, `$0.20/$0.80` batch; `GPT-4o-mini`: `$0.15/$0.075/$0.60` std, `$0.075/$0.30` batch; `Gemini 2.5 Flash Lite`: `$0.10/$0.01/$0.40` std, `$0.05/$0.20` batch; per 1M tokens):

| Scenario | LLM Cost | Savings vs Naive | Notes |
|---|---:|---:|---|
| **Naive full backfill** (100M, single-call `GPT-4.1-mini` std, unpruned `580 in / 240 out`) | **$61,600** | 1× | Unviable for routine refreshes |
| **Optimized initial backfill** (60% no-LLM + 32% `Gemini 2.5 Flash Lite` Batch + 8% `GPT-4.1-mini` Batch, `210 in / 125 out`) | **$2,272** | **27.1×** | One-time cold start |
| **All-OpenAI initial backfill** (60% no-LLM + 32% `GPT-4o-mini` Batch + 8% `GPT-4.1-mini` Batch) | **$2,840** | **21.7×** | Single vendor |
| **Monthly incremental LLM refresh** (10M changed/new records = 10% churn, optimized) | **$227.20 / mo** | **27.1× vs $6,160** | Dominant lever is routing + CDC |
| **Full initial embeddings** (56M unique people × 80 tok, `text-embedding-3-small` @ `$0.02/1M`) | **$89.60** | — | `$8.96 / mo` incremental |

**Steady-State Monthly Total (100M corpus, 10M refreshed/month):**

| Component | Monthly USD |
|---|---:|
| S3 raw deliveries + snapshots (~1.2 TB) | $28.00 |
| PostgreSQL RDS HA (metadata, lineage, PII vault) | $450.00 |
| Sharded OpenSearch / `pgvector` (`56M` 384-dim vectors, quantized) | $950.00 |
| Spark / DuckDB incremental ER blocking & clustering compute | $180.00 |
| Dagster / Kubernetes orchestration & observability | $240.00 |
| LLM incremental enrichment (10M changed, tiered Batch API) | $227.20 |
| Incremental embeddings (5.6M updated people) | $8.96 |
| Human review sampling (1% of escalations, QA contractor) | $600.00 |
| **Total Monthly Steady-State** | **$2,684.16 / mo** (**$268.42 per 1M refreshed**) |

> **Key takeaway:** Once CDC, routing, pruning, batching, and prompt caching are in place, LLM inference accounts for only **~8.5%** of total monthly cost; vector/search infrastructure (**35%**) and human QA (**22%**) dominate.

---

## 7. Assumptions & Disclaimers

1. **Unseen evaluation inputs:** `hiresense run --input <dir> --output <dir>` never reads `truth.csv` and runs purely on `provider_a.jsonl`, `provider_b.csv`, `provider_c.jsonl`, and optional `updates/`.
2. **Date semantics:** Only `YYYY-MM-DD` dates are accepted; malformed dates are quarantined. When `updated_at` is missing, records remain ingestible and fall back to lowest recency priority during golden-profile conflict resolution.
3. **Seniority taxonomy:** Ambiguous titles (`Member of Technical Staff`, `Consultant`, `Specialist`, `Associate`, `Analyst`, `AVP`, `Ninja`) intentionally map to `unknown` and enter human review rather than forcing a brittle guess.
4. **LLM backend flexibility:** Default `.env.example` targets local Ollama (`http://localhost:11434/v1`) with zero credentials; switching to OpenAI, Groq, OpenRouter, Gemini OpenAI-compat, or vLLM requires only setting `LLM_BASE_URL`, `LLM_API_KEY`, `LLM_MODEL`, and `LLM_SMALL_MODEL`. If no model endpoint is reachable under `LLM_MODE=auto`, the pipeline falls back to a clearly labeled `offline-deterministic` extractor (never disguised as an LLM).
5. **Reversible merges vs re-clustering:** Manual merges/splits are recorded in `merge_events` with full prior-link snapshots and can be atomically undone via `hiresense unmerge <merge_id>`.
6. **AI coding tool disclosure:** This repository was designed, implemented, tested, and documented with assistance from an AI coding agent (**Antigravity** / Gemini Helium). All evaluation metrics, failure analyses, unit economics calculations, and test runs were executed locally and verified directly from tool outputs.
