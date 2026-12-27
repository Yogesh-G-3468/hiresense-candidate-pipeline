"""Entity resolution evaluation: pairwise P/R/F1, B-cubed F1, and homonym false-merge rate."""

from __future__ import annotations

import csv
from collections import defaultdict
from pathlib import Path
from typing import Any

from hiresense.er.blocking import generate_candidate_pairs
from hiresense.er.clustering import cluster_scored_pairs
from hiresense.er.features import PairFeatureExtractor
from hiresense.er.matchers import PairMatcher
from hiresense.er.resolver import _load_er_records
from hiresense.er.train import load_truth, split_person_ids
from hiresense.storage.db import DatabaseManager


def compute_clustering_metrics(
    truth_map: dict[tuple[str, str], str],
    pred_map: dict[tuple[str, str], str],
) -> dict[str, Any]:
    """Compute exact pairwise P/R/F1 and B-cubed P/R/F1 over shared record keys."""
    keys = sorted(set(truth_map) & set(pred_map))
    if not keys:
        return {"records": 0, "pairwise_precision": 0.0, "pairwise_recall": 0.0, "pairwise_f1": 0.0}

    true_clusters: dict[str, list[tuple[str, str]]] = defaultdict(list)
    pred_clusters: dict[str, list[tuple[str, str]]] = defaultdict(list)
    for k in keys:
        true_clusters[truth_map[k]].append(k)
        pred_clusters[pred_map[k]].append(k)

    def _pairs(m: dict[str, list[tuple[str, str]]]) -> int:
        return sum(len(v) * (len(v) - 1) // 2 for v in m.values())

    true_pairs_total = _pairs(true_clusters)
    pred_pairs_total = _pairs(pred_clusters)

    # TP pairs via contingency table
    tp = 0
    for _pid, members in pred_clusters.items():
        counts: dict[str, int] = defaultdict(int)
        for k in members:
            counts[truth_map[k]] += 1
        tp += sum(c * (c - 1) // 2 for c in counts.values())

    fp = pred_pairs_total - tp
    fn = true_pairs_total - tp

    precision = tp / pred_pairs_total if pred_pairs_total > 0 else (1.0 if true_pairs_total == 0 else 0.0)
    recall = tp / true_pairs_total if true_pairs_total > 0 else 1.0
    f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0

    # B-cubed precision / recall
    bc_p_sum = 0.0
    bc_r_sum = 0.0
    for k in keys:
        pc = pred_clusters[pred_map[k]]
        tc = true_clusters[truth_map[k]]
        same = sum(1 for other in pc if truth_map[other] == truth_map[k])
        bc_p_sum += same / len(pc)
        bc_r_sum += same / len(tc)
    bc_p = bc_p_sum / len(keys)
    bc_r = bc_r_sum / len(keys)
    bc_f1 = (2 * bc_p * bc_r / (bc_p + bc_r)) if (bc_p + bc_r) > 0 else 0.0

    return {
        "records": len(keys),
        "true_pairs": true_pairs_total,
        "pred_pairs": pred_pairs_total,
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "pairwise_precision": round(precision, 4),
        "pairwise_recall": round(recall, 4),
        "pairwise_f1": round(f1, 4),
        "bcubed_precision": round(bc_p, 4),
        "bcubed_recall": round(bc_r, 4),
        "bcubed_f1": round(bc_f1, 4),
    }


def evaluate_matches_csv(matches_csv: Path, truth_csv: Path) -> dict[str, Any]:
    truth = load_truth(truth_csv)
    pred: dict[tuple[str, str], str] = {}
    with matches_csv.open("r", encoding="utf-8") as fh:
        for row in csv.DictReader(fh):
            pred[(row["provider"].strip(), row["record_id"].strip())] = row["person_id"].strip()
    return compute_clustering_metrics(truth, pred)


def compare_er_matchers(
    db: DatabaseManager,
    truth_csv: Path,
    matchers: list[PairMatcher],
    *,
    train_ratio: float = 0.4,
    seed: int = 42,
    use_conflict_guard: bool = True,
) -> dict[str, Any]:
    """Compare Rules baseline vs Fellegi-Sunter vs Hybrid ML on held-out unseen person_ids."""
    truth = load_truth(truth_csv)
    _, test_pids = split_person_ids(truth, train_ratio=train_ratio, seed=seed)

    with db.session() as session:
        records, _ = _load_er_records(session)

    pairs = generate_candidate_pairs(records)
    extractor = PairFeatureExtractor(records)
    pair_feats = [(ia, ib, extractor.compute(records[ia], records[ib])) for ia, ib in pairs]

    # Measure blocking recall ceiling
    truth_test = {
        (r.provider, r.record_id): truth[(r.provider, r.record_id)]
        for r in records
        if (r.provider, r.record_id) in truth and truth[(r.provider, r.record_id)] in test_pids
    }
    true_clusters_test: dict[str, list[int]] = defaultdict(list)
    for r in records:
        pid = truth_test.get((r.provider, r.record_id))
        if pid:
            true_clusters_test[pid].append(r.idx)
    total_test_true_pairs = sum(len(v) * (len(v) - 1) // 2 for v in true_clusters_test.values())
    blocked_true_pairs = sum(
        1
        for ia, ib in pairs
        if truth_test.get((records[ia].provider, records[ia].record_id)) is not None
        and truth_test.get((records[ia].provider, records[ia].record_id))
        == truth_test.get((records[ib].provider, records[ib].record_id))
    )
    blocking_recall = blocked_true_pairs / total_test_true_pairs if total_test_true_pairs else 1.0

    # Fit unsupervised Fellegi-Sunter EM if present (zero labels!)
    import numpy as np

    feat_mat = np.asarray([pf[2] for pf in pair_feats], dtype=np.float64) if pair_feats else np.zeros((0, 20))
    results: dict[str, Any] = {
        "candidate_pairs": len(pairs),
        "test_true_pairs": total_test_true_pairs,
        "blocking_recall": round(blocking_recall, 4),
        "matchers": {},
    }

    for m in matchers:
        if hasattr(m, "fit_unsupervised") and feat_mat.shape[0] >= 50:
            m.fit_unsupervised(feat_mat)
        scored_edges = []
        for ia, ib, feats in pair_feats:
            sc, expl = m.score_pair(feats, records[ia], records[ib])
            if sc >= m.threshold:
                scored_edges.append((ia, ib, sc, expl))

        clusters, _ = cluster_scored_pairs(
            records,
            scored_edges,
            threshold=m.threshold,
            use_conflict_guard=use_conflict_guard and m.name != "rules_baseline",
        )
        pred_map_all: dict[tuple[str, str], str] = {}
        pred_map_test: dict[tuple[str, str], str] = {}
        for c_i, cl in enumerate(clusters):
            cid = f"C{c_i:05d}"
            for idx in cl:
                key = (records[idx].provider, records[idx].record_id)
                pred_map_all[key] = cid
                if key in truth_test:
                    pred_map_test[key] = cid

        # Same-name false merges overall (incl. birthday-paradox collisions with missing contacts)
        homonym_fp = 0
        # Dedicated seeded homonym pairs (P00001..P00060 created with identical common names + distinct contacts)
        seeded_homonyms = {f"P{i:05d}" for i in range(1, 61)}
        seeded_homonym_fp = 0
        for cl in clusters:
            cl_tpids = {truth.get((records[idx].provider, records[idx].record_id)) for idx in cl}
            cl_tpids.discard(None)
            if len(cl_tpids) > 1 and (cl_tpids & seeded_homonyms):
                seeded_homonym_fp += 1
            for a_i in range(len(cl)):
                ra = records[cl[a_i]]
                pa = truth.get((ra.provider, ra.record_id))
                if not pa or not ra.name_full_norm:
                    continue
                for b_i in range(a_i + 1, len(cl)):
                    rb = records[cl[b_i]]
                    pb = truth.get((rb.provider, rb.record_id))
                    if pb and pa != pb and ra.name_full_norm == rb.name_full_norm:
                        homonym_fp += 1

        test_metrics = compute_clustering_metrics(truth_test, pred_map_test)
        all_metrics = compute_clustering_metrics(truth, pred_map_all)
        test_metrics["homonym_false_merges"] = homonym_fp
        test_metrics["seeded_homonym_false_merges"] = seeded_homonym_fp
        results["matchers"][m.name] = {
            "threshold": m.threshold,
            "held_out_test": test_metrics,
            "overall": all_metrics,
        }
    return results
