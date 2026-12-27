"""Conflict-aware entity clustering preventing transitive chaining across homonyms."""

from __future__ import annotations

from collections import defaultdict
from typing import Any

from hiresense.er.blocking import ERRecord


def _has_hard_conflict(a: ERRecord, b: ERRecord) -> bool:
    """True when two records carry clearly incompatible personal identifiers."""
    if a.email_norm and b.email_norm:
        if a.email_norm != b.email_norm and a.email_local != b.email_local:
            # Allow only if phone matches identically (person updated email address)
            if not (a.phone_norm and b.phone_norm and a.phone_norm == b.phone_norm):
                return True
    if a.phone_norm and b.phone_norm and a.phone_norm != b.phone_norm:
        if not (a.email_norm and b.email_norm and (a.email_norm == b.email_norm or a.email_local == b.email_local)):
            return True
    return False


def cluster_scored_pairs(
    records: list[ERRecord],
    scored_edges: list[tuple[int, int, float, dict[str, Any]]],
    *,
    threshold: float,
    use_conflict_guard: bool = True,
) -> tuple[list[list[int]], dict[int, tuple[float, dict[str, Any]]]]:
    """Greedy high-confidence-first agglomerative clustering with cannot-link constraints."""
    n = len(records)
    parent = list(range(n))
    members: dict[int, list[int]] = {i: [i] for i in range(n)}
    best_link_info: dict[int, tuple[float, dict[str, Any]]] = {
        i: (1.0, {"method": "singleton"}) for i in range(n)
    }

    def find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    # Sort edges highest confidence first so strong matches form clean cores before weaker bridges
    passing = [e for e in scored_edges if e[2] >= threshold]
    passing.sort(key=lambda e: -e[2])

    for i, j, score, expl in passing:
        ri, rj = find(i), find(j)
        if ri == rj:
            continue

        if use_conflict_guard:
            # Check pairwise cannot-link constraints across the two candidate clusters!
            conflict = False
            for mi in members[ri]:
                for mj in members[rj]:
                    if _has_hard_conflict(records[mi], records[mj]):
                        conflict = True
                        break
                if conflict:
                    break
            if conflict:
                continue

        # Merge smaller cluster into larger cluster deterministically
        if len(members[ri]) < len(members[rj]):
            ri, rj = rj, ri
        parent[rj] = ri
        for m in members[rj]:
            members[ri].append(m)
        del members[rj]
        best_link_info[j] = (score, expl)
        if best_link_info[i][1].get("method") == "singleton":
            best_link_info[i] = (score, expl)

    grouped: dict[int, list[int]] = defaultdict(list)
    for i in range(n):
        grouped[find(i)].append(i)
    clusters = [sorted(v) for v in grouped.values()]
    clusters.sort(key=lambda c: (records[c[0]].provider, records[c[0]].record_id))
    return clusters, best_link_info
