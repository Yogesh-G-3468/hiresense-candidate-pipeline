"""Multi-pass candidate blocking (sub-quadratic scalability + Provider C TF-IDF pass)."""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import linear_kernel


@dataclass(frozen=True)
class ERRecord:
    """Normalized record representation used for blocking, feature computation, and clustering."""

    idx: int
    provider: str
    record_id: str
    name_raw: str | None
    name_full_norm: str
    first_canon: str
    last_norm: str
    first_is_initial: bool
    email_norm: str | None
    email_local: str
    phone_norm: str | None
    city_norm: str | None
    company_norm: str | None
    title_norm: str | None
    seniority: str
    skills_norm: frozenset[str]
    years_exp: float | None
    updated_at: str | None
    text_for_blocking: str


def generate_candidate_pairs(
    records: list[ERRecord],
    *,
    max_block_size: int = 80,
    tfidf_top_k: int = 8,
    tfidf_min_sim: float = 0.42,
) -> set[tuple[int, int]]:
    """Multi-pass blocking yielding high-recall candidate pairs (i < j)."""
    pairs: set[tuple[int, int]] = set()
    n = len(records)
    if n < 2:
        return pairs

    # Pass 1 & 2: Exact identifier blocks (never capped aggressively)
    email_blocks: dict[str, list[int]] = defaultdict(list)
    phone_blocks: dict[str, list[int]] = defaultdict(list)
    # Pass 3: (first_initial + last_name)
    fi_last_blocks: dict[str, list[int]] = defaultdict(list)
    # Pass 4: (last_name[:4], city)
    last4_city_blocks: dict[tuple[str, str], list[int]] = defaultdict(list)
    # Pass 5: (company, last_name[:3]) — catches city moves + spelling typos!
    comp_last3_blocks: dict[tuple[str, str], list[int]] = defaultdict(list)
    # Pass 6: (email_local) — catches corporate alias domain changes (e.g. @example.com vs @corp.example.com)!
    email_local_blocks: dict[str, list[int]] = defaultdict(list)

    for r in records:
        if r.email_norm:
            email_blocks[r.email_norm].append(r.idx)
        if r.email_local and len(r.email_local) >= 5:
            email_local_blocks[r.email_local].append(r.idx)
        if r.phone_norm:
            phone_blocks[r.phone_norm].append(r.idx)
        if r.first_canon and r.last_norm:
            fi_last_blocks[f"{r.first_canon[0]}:{r.last_norm}"].append(r.idx)
        if r.last_norm and r.city_norm:
            last4_city_blocks[(r.last_norm[:4], r.city_norm)].append(r.idx)
        if r.company_norm and r.last_norm:
            comp_last3_blocks[(r.company_norm.lower(), r.last_norm[:3])].append(r.idx)

    def _emit_from_blocks(blocks: dict[object, list[int]], cap: int | None) -> None:
        for idxs in blocks.values():
            if len(idxs) < 2:
                continue
            if cap is not None and len(idxs) > cap:
                continue
            for a_i in range(len(idxs)):
                ia = idxs[a_i]
                for b_i in range(a_i + 1, len(idxs)):
                    ib = idxs[b_i]
                    pairs.add((ia, ib) if ia < ib else (ib, ia))

    _emit_from_blocks(email_blocks, cap=None)
    _emit_from_blocks(phone_blocks, cap=None)
    _emit_from_blocks(email_local_blocks, cap=30)
    _emit_from_blocks(fi_last_blocks, cap=max_block_size)
    _emit_from_blocks(last4_city_blocks, cap=max_block_size)
    _emit_from_blocks(comp_last3_blocks, cap=max_block_size)

    # Pass 7: Character n-gram TF-IDF blocking specifically to boost recall for sparse Provider C records
    pc_idxs = [r.idx for r in records if r.provider == "provider_c" and r.text_for_blocking]
    if pc_idxs:
        corpus = [r.text_for_blocking for r in records]
        vec = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), min_df=2, max_features=30000)
        mat = vec.fit_transform(corpus)
        pc_mat = mat[pc_idxs]
        sims = linear_kernel(pc_mat, mat)
        for row_i, src_idx in enumerate(pc_idxs):
            row = sims[row_i]
            top_indices = row.argsort()[-(tfidf_top_k + 1) :][::-1]
            for cand_idx in top_indices:
                if cand_idx == src_idx:
                    continue
                if float(row[cand_idx]) < tfidf_min_sim:
                    break
                ia, ib = (src_idx, int(cand_idx)) if src_idx < cand_idx else (int(cand_idx), src_idx)
                pairs.add((ia, ib))

    return pairs
