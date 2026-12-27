"""Unified Hybrid Search index: PostgreSQL (pgvector HNSW + tsvector RRF) and SQLite (FTS5 + cosine RRF)."""

from __future__ import annotations

import hashlib
import json
import re
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import Any

import numpy as np
from sqlalchemy import delete, select, text

from hiresense.search.embeddings import EmbeddingProvider
from hiresense.storage.db import DatabaseManager
from hiresense.storage.models import CandidateEmbedding, PersonEntity

_FTS_SAFE_RE = re.compile(r"[A-Za-z0-9]+")


@dataclass
class SearchHit:
    person_id: str
    score: float
    bm25_rank: int | None
    vector_rank: int | None
    mode: str
    canonical_name: str | None
    canonical_city: str | None
    canonical_company: str | None
    canonical_title: str | None
    canonical_seniority: str
    canonical_skills: list[str]
    canonical_years_experience: float | None
    injection_flagged: bool


def build_person_search_text(pe: PersonEntity) -> str:
    skills = json.loads(pe.canonical_skills_json or "[]")
    parts = [
        pe.canonical_name or "",
        pe.canonical_seniority if pe.canonical_seniority != "unknown" else "",
        pe.canonical_title or "",
        pe.canonical_company or "",
        pe.canonical_city or "",
        ", ".join(str(s) for s in skills),
        f"{int(pe.canonical_years_experience)} years experience" if pe.canonical_years_experience is not None else "",
    ]
    return " | ".join(p for p in parts if p).strip()


def _to_fts_query(raw_query: str) -> str:
    tokens = _FTS_SAFE_RE.findall(raw_query.lower())
    if not tokens:
        return ""
    # Use OR so partial lexical matches still contribute to RRF alongside vector rank
    return " OR ".join(f'"{t}"*' for t in tokens[:12])


def _to_pg_tsquery(raw_query: str) -> str:
    """Build a safe OR-joined PostgreSQL tsquery from alphanumeric tokens (matches SQLite FTS5 parity)."""
    tokens = _FTS_SAFE_RE.findall(raw_query.lower())
    if not tokens:
        return ""
    return " | ".join(tokens[:12])


def _pg_vector_literal(vec: np.ndarray) -> str:
    return "[" + ",".join(f"{float(x):.6f}" for x in vec.tolist()) + "]"


class HybridSearchIndex:
    """Indexes golden person entities and executes lexical, dense, or hybrid RRF search."""

    def __init__(self, db: DatabaseManager, embedder: EmbeddingProvider) -> None:
        self.db = db
        self.embedder = embedder

    def rebuild(self, *, only_changed: bool = True) -> dict[str, int]:
        """Incrementally embed active person entities and remove deleted/inactive entries."""
        with self.db.session() as session:
            active_people = list(
                session.scalars(select(PersonEntity).where(PersonEntity.is_active.is_(True)))
            )
            active_ids = {p.person_id for p in active_people}
            existing = {
                row.person_id: row
                for row in session.scalars(select(CandidateEmbedding))
            }

            removed = 0
            for pid in list(existing.keys()):
                if pid not in active_ids:
                    session.execute(delete(CandidateEmbedding).where(CandidateEmbedding.person_id == pid))
                    if self.db.is_sqlite:
                        session.execute(text("DELETE FROM candidate_fts WHERE person_id = :pid"), {"pid": pid})
                    elif self.db.is_postgres:
                        session.execute(text("DELETE FROM candidate_search_pg WHERE person_id = :pid"), {"pid": pid})
                    removed += 1

            to_embed: list[tuple[PersonEntity, str, str]] = []
            for p in active_people:
                st = build_person_search_text(p)
                ch = hashlib.sha256(f"{self.embedder.name}:{st}".encode()).hexdigest()[:32]
                ex = existing.get(p.person_id)
                if only_changed and ex is not None and ex.content_hash == ch and ex.embedding_model == self.embedder.name:
                    continue
                to_embed.append((p, st, ch))

            if to_embed:
                texts = [item[1] for item in to_embed]
                vecs = self.embedder.embed(texts)
                now = datetime.now(UTC)
                for (p, st, ch), vec in zip(to_embed, vecs, strict=True):
                    blob = np.asarray(vec, dtype=np.float32).tobytes()
                    row = existing.get(p.person_id)
                    if row is None:
                        session.add(
                            CandidateEmbedding(
                                person_id=p.person_id,
                                search_text=st,
                                embedding_blob=blob,
                                embedding_dim=int(vec.shape[0]),
                                embedding_model=self.embedder.name,
                                content_hash=ch,
                                updated_at=now,
                            )
                        )
                    else:
                        row.search_text = st
                        row.embedding_blob = blob
                        row.embedding_dim = int(vec.shape[0])
                        row.embedding_model = self.embedder.name
                        row.content_hash = ch
                        row.updated_at = now

                    if self.db.is_sqlite:
                        session.execute(text("DELETE FROM candidate_fts WHERE person_id = :pid"), {"pid": p.person_id})
                        session.execute(
                            text("INSERT INTO candidate_fts(person_id, search_text) VALUES (:pid, :st)"),
                            {"pid": p.person_id, "st": st},
                        )
                    elif self.db.is_postgres:
                        vlit = _pg_vector_literal(vec)
                        session.execute(
                            text(
                                """
                                INSERT INTO candidate_search_pg(person_id, search_text, embedding, updated_at)
                                VALUES (:pid, :st, CAST(:emb AS vector), NOW())
                                ON CONFLICT (person_id) DO UPDATE
                                SET search_text = EXCLUDED.search_text,
                                    embedding = EXCLUDED.embedding,
                                    updated_at = NOW()
                                """
                            ),
                            {"pid": p.person_id, "st": st, "emb": vlit},
                        )

            return {"indexed": len(to_embed), "removed": removed, "total_active": len(active_people)}

    def search(
        self,
        query: str,
        *,
        mode: str = "hybrid",  # lexical | vector | hybrid
        city: str | None = None,
        seniority: str | None = None,
        skills: list[str] | None = None,
        company: str | None = None,
        min_years_experience: float | None = None,
        limit: int = 10,
        rrf_k: int = 60,
        fetch_k: int = 60,
    ) -> list[SearchHit]:
        """Run filtered lexical, vector, or Reciprocal Rank Fusion (RRF) hybrid search."""
        with self.db.session() as session:
            # 1) Apply structured filters against active PersonEntity table
            stmt = select(PersonEntity).where(PersonEntity.is_active.is_(True))
            if city:
                stmt = stmt.where(PersonEntity.canonical_city.ilike(f"%{city.strip()}%"))
            if seniority:
                stmt = stmt.where(PersonEntity.canonical_seniority == seniority.strip().lower())
            if company:
                stmt = stmt.where(PersonEntity.canonical_company.ilike(f"%{company.strip()}%"))
            if min_years_experience is not None:
                stmt = stmt.where(PersonEntity.canonical_years_experience >= float(min_years_experience))

            candidates = list(session.scalars(stmt))
            if skills:
                req_skills = [s.strip().lower() for s in skills if s.strip()]
                filtered = []
                for pe in candidates:
                    ps = {str(x).lower() for x in json.loads(pe.canonical_skills_json or "[]")}
                    if all(any(req in psk for psk in ps) for req in req_skills):
                        filtered.append(pe)
                candidates = filtered

            if not candidates:
                return []

            allowed: dict[str, PersonEntity] = {p.person_id: p for p in candidates}

            # 2) Compute lexical and vector rankings
            bm25_ranks: dict[str, int] = {}
            vec_ranks: dict[str, int] = {}

            if self.db.is_postgres:
                bm25_ranks, vec_ranks = self._rank_postgres(
                    session, query, mode, allowed, fetch_k
                )
            else:
                bm25_ranks, vec_ranks = self._rank_sqlite(
                    session, query, mode, allowed, fetch_k
                )

            # 3) Fuse with Reciprocal Rank Fusion (RRF)
            scores: dict[str, float] = {}
            if mode == "lexical":
                for pid, r in bm25_ranks.items():
                    scores[pid] = 1.0 / (rrf_k + r)
            elif mode == "vector":
                for pid, r in vec_ranks.items():
                    scores[pid] = 1.0 / (rrf_k + r)
            else:
                all_ids = set(bm25_ranks) | set(vec_ranks)
                for pid in all_ids:
                    s = 0.0
                    if pid in bm25_ranks:
                        s += 1.0 / (rrf_k + bm25_ranks[pid])
                    if pid in vec_ranks:
                        s += 1.0 / (rrf_k + vec_ranks[pid])
                    scores[pid] = s

            ranked_ids = sorted(scores.items(), key=lambda kv: (-kv[1], kv[0]))[:limit]
            hits: list[SearchHit] = []
            for pid, sc in ranked_ids:
                pe = allowed[pid]
                hits.append(
                    SearchHit(
                        person_id=pid,
                        score=round(float(sc), 6),
                        bm25_rank=bm25_ranks.get(pid),
                        vector_rank=vec_ranks.get(pid),
                        mode=mode,
                        canonical_name=pe.canonical_name,
                        canonical_city=pe.canonical_city,
                        canonical_company=pe.canonical_company,
                        canonical_title=pe.canonical_title,
                        canonical_seniority=pe.canonical_seniority,
                        canonical_skills=json.loads(pe.canonical_skills_json or "[]"),
                        canonical_years_experience=pe.canonical_years_experience,
                        injection_flagged=pe.injection_flagged,
                    )
                )
            return hits

    def _rank_sqlite(
        self,
        session: Any,
        query: str,
        mode: str,
        allowed: dict[str, PersonEntity],
        fetch_k: int,
    ) -> tuple[dict[str, int], dict[str, int]]:
        bm25_ranks: dict[str, int] = {}
        vec_ranks: dict[str, int] = {}
        allowed_set = set(allowed.keys())

        if mode in ("lexical", "hybrid"):
            fts_q = _to_fts_query(query)
            if fts_q:
                rows = session.execute(
                    text(
                        "SELECT person_id, bm25(candidate_fts) AS rank_score "
                        "FROM candidate_fts WHERE candidate_fts MATCH :q "
                        "ORDER BY rank_score ASC LIMIT :lim"
                    ),
                    {"q": fts_q, "lim": max(fetch_k * 5, 300)},
                ).fetchall()
                r_num = 1
                for pid, _ in rows:
                    if pid in allowed_set:
                        bm25_ranks[pid] = r_num
                        r_num += 1
                        if r_num > fetch_k:
                            break

        if mode in ("vector", "hybrid"):
            q_vec = self.embedder.embed([query])[0]
            emb_rows = list(
                session.scalars(
                    select(CandidateEmbedding).where(CandidateEmbedding.person_id.in_(allowed_set))
                )
            )
            if emb_rows:
                pids = [er.person_id for er in emb_rows]
                mat = np.vstack(
                    [np.frombuffer(er.embedding_blob, dtype=np.float32) for er in emb_rows]
                )
                sims = mat @ q_vec
                order = np.argsort(-sims)[:fetch_k]
                for rank_i, idx in enumerate(order, start=1):
                    vec_ranks[pids[int(idx)]] = rank_i
        return bm25_ranks, vec_ranks

    def _rank_postgres(
        self,
        session: Any,
        query: str,
        mode: str,
        allowed: dict[str, PersonEntity],
        fetch_k: int,
    ) -> tuple[dict[str, int], dict[str, int]]:
        bm25_ranks: dict[str, int] = {}
        vec_ranks: dict[str, int] = {}
        allowed_list = list(allowed.keys())

        if mode in ("lexical", "hybrid"):
            pg_tsq = _to_pg_tsquery(query)
            if pg_tsq:
                rows = session.execute(
                    text(
                        """
                        SELECT person_id, ts_rank_cd(tsv, to_tsquery('english', :q)) AS score
                        FROM candidate_search_pg
                        WHERE person_id = ANY(:pids) AND tsv @@ to_tsquery('english', :q)
                        ORDER BY score DESC, person_id ASC
                        LIMIT :lim
                        """
                    ),
                    {"q": pg_tsq, "pids": allowed_list, "lim": fetch_k},
                ).fetchall()
                for r_i, (pid, _) in enumerate(rows, start=1):
                    bm25_ranks[pid] = r_i

        if mode in ("vector", "hybrid"):
            q_vec = self.embedder.embed([query])[0]
            vlit = _pg_vector_literal(q_vec)
            rows = session.execute(
                text(
                    """
                    SELECT person_id
                    FROM candidate_search_pg
                    WHERE person_id = ANY(:pids)
                    ORDER BY embedding <=> CAST(:emb AS vector) ASC
                    LIMIT :lim
                    """
                ),
                {"pids": allowed_list, "emb": vlit, "lim": fetch_k},
            ).fetchall()
            for r_i, (pid,) in enumerate(rows, start=1):
                vec_ranks[pid] = r_i
        return bm25_ranks, vec_ranks
