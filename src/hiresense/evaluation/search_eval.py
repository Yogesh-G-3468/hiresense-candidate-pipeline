"""Optional Depth: Hybrid Search evaluation (BM25 lexical vs Dense vector vs Hybrid RRF)."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

from sqlalchemy import select

from hiresense.search.index import HybridSearchIndex
from hiresense.storage.db import DatabaseManager
from hiresense.storage.models import PersonEntity


def evaluate_search_modes(
    db: DatabaseManager,
    search_index: HybridSearchIndex,
    queries_path: Path | None = None,
    *,
    k: int = 10,
) -> dict[str, Any]:
    """Evaluate lexical vs vector vs hybrid RRF using graded relevance derived from golden profiles."""
    if queries_path is not None and queries_path.exists():
        queries = [
            json.loads(line)
            for line in queries_path.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
    else:
        queries = _default_query_suite()

    with db.session() as session:
        people = [
            {
                "person_id": p.person_id,
                "city": (p.canonical_city or "").lower(),
                "company": (p.canonical_company or "").lower(),
                "title": (p.canonical_title or "").lower(),
                "seniority": (p.canonical_seniority or "").lower(),
                "skills": {str(s).lower() for s in json.loads(p.canonical_skills_json or "[]")},
            }
            for p in session.scalars(select(PersonEntity).where(PersonEntity.is_active.is_(True)))
        ]

    summary: dict[str, Any] = {"queries": len(queries), "k": k, "modes": {}}
    for mode in ("lexical", "vector", "hybrid"):
        r5_list, r10_list, mrr_list, ndcg_list = [], [], [], []
        for q in queries:
            rel_ids = _relevant_ids(people, q["criteria"])
            if not rel_ids:
                continue
            hits = search_index.search(q["query"], mode=mode, limit=k, fetch_k=80)
            hit_ids = [h.person_id for h in hits]
            rel_at_5 = sum(1 for pid in hit_ids[:5] if pid in rel_ids)
            rel_at_10 = sum(1 for pid in hit_ids[:k] if pid in rel_ids)
            denom = min(len(rel_ids), 5)
            r5_list.append(rel_at_5 / denom)
            r10_list.append(rel_at_10 / min(len(rel_ids), k))
            rr = 0.0
            for rank_i, pid in enumerate(hit_ids, start=1):
                if pid in rel_ids:
                    rr = 1.0 / rank_i
                    break
            mrr_list.append(rr)
            dcg = sum(
                (1.0 / math.log2(rank_i + 1))
                for rank_i, pid in enumerate(hit_ids[:k], start=1)
                if pid in rel_ids
            )
            ideal = sum(1.0 / math.log2(i + 1) for i in range(1, min(len(rel_ids), k) + 1))
            ndcg_list.append(dcg / ideal if ideal > 0 else 0.0)

        n = max(1, len(r5_list))
        summary["modes"][mode] = {
            "precision_at_5": round(sum(r5_list) / n, 4),
            "precision_at_10": round(sum(r10_list) / n, 4),
            "mrr": round(sum(mrr_list) / n, 4),
            "ndcg_at_10": round(sum(ndcg_list) / n, 4),
        }
    return summary


def _relevant_ids(people: list[dict[str, Any]], criteria: dict[str, Any]) -> set[str]:
    out: set[str] = set()
    req_city = criteria.get("city", "").lower()
    req_sen = criteria.get("seniority", "").lower()
    req_comp = criteria.get("company", "").lower()
    req_skills = [s.lower() for s in criteria.get("skills", [])]
    for p in people:
        if req_city and req_city not in p["city"]:
            continue
        if req_sen and p["seniority"] != req_sen:
            continue
        if req_comp and req_comp not in p["company"]:
            continue
        if req_skills and not all(rs in p["skills"] for rs in req_skills):
            continue
        out.add(p["person_id"])
    return out


def _default_query_suite() -> list[dict[str, Any]]:
    return [
        {"query": "senior Java engineers in Bengaluru Kafka", "criteria": {"city": "bengaluru", "seniority": "senior", "skills": ["java", "kafka"]}},
        {"query": "backend JVM Spring Boot architect Bangalore", "criteria": {"city": "bengaluru", "skills": ["java", "spring boot"]}},
        {"query": "PyTorch RAG LLM machine learning engineer", "criteria": {"skills": ["pytorch", "rag"]}},
        {"query": "React TypeScript frontend developer Next.js", "criteria": {"skills": ["react", "typescript"]}},
        {"query": "k8s Terraform SRE platform engineer", "criteria": {"skills": ["kubernetes", "terraform"]}},
        {"query": "Airflow dbt Snowflake data pipeline engineer", "criteria": {"skills": ["airflow", "snowflake"]}},
        {"query": "fintech payments Go Redis microservices", "criteria": {"skills": ["go", "redis"]}},
        {"query": "Kotlin Android Swift mobile developer", "criteria": {"skills": ["kotlin", "android"]}},
    ]
