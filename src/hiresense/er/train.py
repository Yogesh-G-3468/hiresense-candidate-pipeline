"""Leakage-free grouped-by-person trainer producing transparent JSON ER model weights."""

from __future__ import annotations

import csv
import random
from pathlib import Path
from typing import Any

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import precision_recall_fscore_support

from hiresense.er.blocking import generate_candidate_pairs
from hiresense.er.features import FEATURE_NAMES, PairFeatureExtractor
from hiresense.er.matchers import LogisticERMatcher
from hiresense.er.resolver import _load_er_records
from hiresense.storage.db import DatabaseManager


def load_truth(truth_csv: Path) -> dict[tuple[str, str], str]:
    truth: dict[tuple[str, str], str] = {}
    with truth_csv.open("r", encoding="utf-8") as fh:
        for row in csv.DictReader(fh):
            truth[(row["provider"].strip(), row["record_id"].strip())] = row["person_id"].strip()
    return truth


def split_person_ids(truth: dict[tuple[str, str], str], train_ratio: float = 0.4, seed: int = 42) -> tuple[set[str], set[str]]:
    """Split strictly by person_id so NO entity leaks between train and held-out test sets."""
    pids = sorted(set(truth.values()))
    rng = random.Random(seed)
    rng.shuffle(pids)
    cut = int(len(pids) * train_ratio)
    return set(pids[:cut]), set(pids[cut:])


def train_logistic_matcher(
    db: DatabaseManager,
    truth_csv: Path,
    output_model_path: Path,
    *,
    train_ratio: float = 0.4,
    seed: int = 42,
) -> dict[str, Any]:
    """Train LogisticRegression strictly on train person_ids and serialize pure JSON weights."""
    truth = load_truth(truth_csv)
    train_pids, test_pids = split_person_ids(truth, train_ratio=train_ratio, seed=seed)

    with db.session() as session:
        records, _ = _load_er_records(session)

    pairs = generate_candidate_pairs(records)
    extractor = PairFeatureExtractor(records)

    x_train: list[list[float]] = []
    y_train: list[int] = []
    x_val: list[list[float]] = []
    y_val: list[int] = []

    for ia, ib in pairs:
        ra, rb = records[ia], records[ib]
        pa = truth.get((ra.provider, ra.record_id))
        pb = truth.get((rb.provider, rb.record_id))
        if not pa or not pb:
            continue
        label = 1 if pa == pb else 0
        feats = extractor.compute(ra, rb)
        # Strict group separation: train ONLY if both entities are in train_pids
        if pa in train_pids and pb in train_pids:
            x_train.append(feats)
            y_train.append(label)
        elif pa in test_pids and pb in test_pids:
            x_val.append(feats)
            y_val.append(label)

    if len(set(y_train)) < 2:
        raise RuntimeError("Training split lacks both positive and negative candidate pairs")

    # Calibrated logistic regression (no artificial balanced prior inflation!)
    clf = LogisticRegression(max_iter=1000, random_state=seed)
    x_tr = np.asarray(x_train, dtype=np.float64)
    y_tr = np.asarray(y_train, dtype=np.int32)
    clf.fit(x_tr, y_tr)

    # Tune precision-oriented F1 threshold strictly on TRAIN probabilities (never peeking at test!)
    probs_tr = clf.predict_proba(x_tr)[:, 1]
    best_th = 0.65
    best_f1 = -1.0
    for th in np.linspace(0.35, 0.96, 62):
        preds = (probs_tr >= th).astype(int)
        prec, rec, f1, _ = precision_recall_fscore_support(y_tr, preds, average="binary", zero_division=0)
        # Prefer high precision (>0.97) to keep homonym false merges near zero
        if prec >= 0.97 and f1 > best_f1:
            best_f1 = float(f1)
            best_th = float(th)
    if best_f1 < 0:
        for th in np.linspace(0.35, 0.96, 62):
            preds = (probs_tr >= th).astype(int)
            _, _, f1, _ = precision_recall_fscore_support(y_tr, preds, average="binary", zero_division=0)
            if f1 > best_f1:
                best_f1 = float(f1)
                best_th = float(th)

    matcher = LogisticERMatcher(
        weights=[float(w) for w in clf.coef_[0]],
        intercept=float(clf.intercept_[0]),
        threshold=best_th,
        feature_names=FEATURE_NAMES,
    )
    meta = {
        "train_ratio": train_ratio,
        "seed": seed,
        "train_people": len(train_pids),
        "test_people": len(test_pids),
        "train_pairs": len(y_train),
        "train_positives": int(sum(y_train)),
        "train_best_f1": round(best_f1, 4),
        "threshold": round(best_th, 4),
    }
    matcher.save_json(output_model_path, metadata=meta)
    return meta
