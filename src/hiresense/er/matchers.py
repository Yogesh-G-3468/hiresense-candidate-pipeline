"""Entity resolution matchers: Rules baseline, unsupervised Fellegi-Sunter, and transparent JSON Logistic ML."""

from __future__ import annotations

import json
import math
from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any

import numpy as np

from hiresense.er.blocking import ERRecord
from hiresense.er.features import FEATURE_NAMES


class PairMatcher(ABC):
    name: str
    threshold: float

    @abstractmethod
    def score_pair(self, feats: list[float], a: ERRecord, b: ERRecord) -> tuple[float, dict[str, Any]]:
        """Return (probability_or_score in [0, 1], explanation dict)."""


class RulesBaselineMatcher(PairMatcher):
    """Deterministic baseline: exact email OR exact phone OR exact (name + city + company)."""

    name = "rules_baseline"
    threshold = 0.5

    def score_pair(self, feats: list[float], a: ERRecord, b: ERRecord) -> tuple[float, dict[str, Any]]:
        f = dict(zip(FEATURE_NAMES, feats, strict=True))
        if f["exact_email"] == 1.0:
            return 1.0, {"rule": "exact_email"}
        if f["exact_phone"] == 1.0:
            return 1.0, {"rule": "exact_phone"}
        if (
            f["name_exact_full"] == 1.0
            and f["city_exact"] == 1.0
            and f["company_exact"] == 1.0
            and f["email_conflict"] == 0.0
            and f["phone_conflict"] == 0.0
        ):
            return 0.9, {"rule": "exact_name_city_company"}
        return 0.0, {"rule": "no_match"}


class FellegiSunterMatcher(PairMatcher):
    """Unsupervised Fellegi-Sunter probabilistic log-odds matcher (works with zero labels!)."""

    name = "fellegi_sunter_em"

    def __init__(self, threshold: float = 0.72) -> None:
        self.threshold = threshold
        # Prior probability a blocked candidate pair is a true match
        self.prior: float = 0.12
        # Default (m = P(agree|match), u = P(agree|non-match)) parameters refined via EM
        self.params: dict[str, tuple[float, float]] = {
            "exact_email": (0.72, 0.0005),
            "email_local_match": (0.78, 0.001),
            "email_conflict": (0.015, 0.68),
            "exact_phone": (0.68, 0.0005),
            "phone_conflict": (0.015, 0.70),
            "name_high": (0.94, 0.08),
            "name_initial_match": (0.14, 0.015),
            "city_exact": (0.82, 0.14),
            "company_exact": (0.80, 0.06),
            "title_high": (0.78, 0.14),
            "skills_high": (0.72, 0.08),
        }

    @staticmethod
    def _binarize(f: dict[str, float]) -> dict[str, int]:
        return {
            "exact_email": int(f["exact_email"] == 1.0),
            "email_local_match": int(f["email_local_match"] == 1.0 and f["exact_email"] == 0.0),
            "email_conflict": int(f["email_conflict"] == 1.0),
            "exact_phone": int(f["exact_phone"] == 1.0),
            "phone_conflict": int(f["phone_conflict"] == 1.0),
            "name_high": int(f["name_jw"] >= 0.88 or f["name_token_sort"] >= 0.86),
            "name_initial_match": int(f["name_initial_match"] == 1.0),
            "city_exact": int(f["city_exact"] == 1.0),
            "company_exact": int(f["company_exact"] == 1.0 or f["company_sim"] >= 0.85),
            "title_high": int(f["title_sim"] >= 0.65),
            "skills_high": int(f["skills_jaccard"] >= 0.40),
        }

    def fit_unsupervised(self, feature_matrix: np.ndarray, iterations: int = 12) -> None:
        """Estimate Fellegi-Sunter m/u probabilities via Expectation-Maximization (no labels!)."""
        n = feature_matrix.shape[0]
        if n < 50:
            return
        idx_map = {name: i for i, name in enumerate(FEATURE_NAMES)}
        cols: dict[str, np.ndarray] = {
            "exact_email": (feature_matrix[:, idx_map["exact_email"]] == 1.0).astype(float),
            "email_local_match": (
                (feature_matrix[:, idx_map["email_local_match"]] == 1.0)
                & (feature_matrix[:, idx_map["exact_email"]] == 0.0)
            ).astype(float),
            "email_conflict": (feature_matrix[:, idx_map["email_conflict"]] == 1.0).astype(float),
            "exact_phone": (feature_matrix[:, idx_map["exact_phone"]] == 1.0).astype(float),
            "phone_conflict": (feature_matrix[:, idx_map["phone_conflict"]] == 1.0).astype(float),
            "name_high": (
                (feature_matrix[:, idx_map["name_jw"]] >= 0.88)
                | (feature_matrix[:, idx_map["name_token_sort"]] >= 0.86)
            ).astype(float),
            "name_initial_match": (feature_matrix[:, idx_map["name_initial_match"]] == 1.0).astype(float),
            "city_exact": (feature_matrix[:, idx_map["city_exact"]] == 1.0).astype(float),
            "company_exact": (
                (feature_matrix[:, idx_map["company_exact"]] == 1.0)
                | (feature_matrix[:, idx_map["company_sim"]] >= 0.85)
            ).astype(float),
            "title_high": (feature_matrix[:, idx_map["title_sim"]] >= 0.65).astype(float),
            "skills_high": (feature_matrix[:, idx_map["skills_jaccard"]] >= 0.40).astype(float),
        }

        prior = self.prior
        params = dict(self.params)
        eps = 1e-4

        for _ in range(iterations):
            # E-step
            log_m = np.full(n, math.log(max(prior, eps)))
            log_u = np.full(n, math.log(max(1.0 - prior, eps)))
            for k, col in cols.items():
                m, u = params[k]
                m = float(np.clip(m, eps, 1.0 - eps))
                u = float(np.clip(u, eps, 1.0 - eps))
                log_m += col * math.log(m) + (1.0 - col) * math.log(1.0 - m)
                log_u += col * math.log(u) + (1.0 - col) * math.log(1.0 - u)
            diff = np.clip(log_m - log_u, -40.0, 40.0)
            gamma = 1.0 / (1.0 + np.exp(-diff))

            # M-step
            g_sum = float(np.sum(gamma))
            u_sum = float(n - g_sum)
            if g_sum < 1.0 or u_sum < 1.0:
                break
            prior = float(np.clip(g_sum / n, 0.01, 0.85))
            for k, col in cols.items():
                # Anchor strong identifiers lightly so EM doesn't flip match/non-match polarity
                if k in ("exact_email", "exact_phone", "email_conflict", "phone_conflict"):
                    m_new = float(np.clip((np.sum(gamma * col) + 2.0 * self.params[k][0]) / (g_sum + 2.0), eps, 1.0 - eps))
                    u_new = float(np.clip((np.sum((1.0 - gamma) * col) + 20.0 * self.params[k][1]) / (u_sum + 20.0), eps, 1.0 - eps))
                else:
                    m_new = float(np.clip((np.sum(gamma * col) + 1.0) / (g_sum + 2.0), eps, 1.0 - eps))
                    u_new = float(np.clip((np.sum((1.0 - gamma) * col) + 1.0) / (u_sum + 2.0), eps, 1.0 - eps))
                params[k] = (m_new, u_new)

        self.prior = prior
        self.params = params

    def score_pair(self, feats: list[float], a: ERRecord, b: ERRecord) -> tuple[float, dict[str, Any]]:
        f = dict(zip(FEATURE_NAMES, feats, strict=True))
        bins = self._binarize(f)
        eps = 1e-4
        log_odds = math.log(max(self.prior, eps) / max(1.0 - self.prior, eps))
        contrib: dict[str, float] = {}
        for k, active in bins.items():
            m, u = self.params[k]
            m = min(max(m, eps), 1.0 - eps)
            u = min(max(u, eps), 1.0 - eps)
            w = math.log(m / u) if active else math.log((1.0 - m) / (1.0 - u))
            # Apply TF rarity adjustment when matching on name alone
            if k == "name_high" and active:
                rarity = f["name_rarity_score"]
                w *= 0.65 + 0.7 * rarity
            log_odds += w
            if abs(w) >= 0.4:
                contrib[k] = round(w, 3)

        # Hard sanity guard for conflicting personal identifiers without matching name+email local
        if f["email_conflict"] == 1.0 and f["exact_phone"] == 0.0:
            log_odds -= 4.5
            contrib["email_conflict_guard"] = -4.5
        prob = 1.0 / (1.0 + math.exp(-max(-40.0, min(40.0, log_odds))))
        return round(prob, 5), {"method": self.name, "log_odds": round(log_odds, 3), "contributions": contrib}


class LogisticERMatcher(PairMatcher):
    """Regularized Logistic Regression matcher exported purely as transparent JSON weights (no pickle!)."""

    name = "hybrid_logistic_ml"

    def __init__(
        self,
        weights: list[float] | None = None,
        intercept: float = -3.0,
        threshold: float = 0.65,
        feature_names: tuple[str, ...] = FEATURE_NAMES,
    ) -> None:
        self.feature_names = feature_names
        self.intercept = intercept
        self.threshold = threshold
        # Strong calibrated default weights (replaced cleanly when models/er_model.json is loaded)
        self.weights = weights or [
            6.5,   # exact_email
            4.2,   # email_local_match
            1.8,   # email_local_jw
            -6.0,  # email_conflict
            6.2,   # exact_phone
            -4.5,  # phone_conflict
            2.6,   # name_jw
            2.2,   # name_token_sort
            1.4,   # name_initial_match
            1.8,   # name_exact_full
            -4.2,  # first_name_conflict
            1.6,   # name_rarity_score
            1.9,   # city_exact
            -1.6,  # city_conflict
            2.8,   # company_exact
            -2.4,  # company_conflict
            1.4,   # company_sim
            1.1,   # title_sim
            2.2,   # skills_jaccard
            1.1,   # years_close
        ]

    def score_pair(self, feats: list[float], a: ERRecord, b: ERRecord) -> tuple[float, dict[str, Any]]:
        logit = self.intercept
        contrib: dict[str, float] = {}
        for fname, val, w in zip(self.feature_names, feats, self.weights, strict=True):
            term = val * w
            logit += term
            if abs(term) >= 0.35:
                contrib[fname] = round(term, 3)

        # Cannot-link homonym safety rail: distinct email local parts AND no matching phone
        f = dict(zip(self.feature_names, feats, strict=True))
        if f["email_conflict"] == 1.0 and f["exact_phone"] == 0.0:
            logit = min(logit, -2.5)
            contrib["cannot_link_email_conflict"] = -2.5
        if f["phone_conflict"] == 1.0 and f["exact_email"] == 0.0 and f["email_local_match"] == 0.0:
            logit -= 1.8
            contrib["phone_conflict_penalty"] = -1.8

        prob = 1.0 / (1.0 + math.exp(-max(-40.0, min(40.0, logit))))
        return round(prob, 5), {
            "method": self.name,
            "logit": round(logit, 3),
            "contributions": dict(sorted(contrib.items(), key=lambda kv: -abs(kv[1]))[:6]),
        }

    def save_json(self, path: Path, metadata: dict[str, Any] | None = None) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "model_type": "logistic_regression_json",
            "feature_names": list(self.feature_names),
            "weights": [round(float(w), 6) for w in self.weights],
            "intercept": round(float(self.intercept), 6),
            "threshold": round(float(self.threshold), 4),
            "metadata": metadata or {},
        }
        path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    @classmethod
    def load_json(cls, path: Path) -> LogisticERMatcher:
        data = json.loads(path.read_text(encoding="utf-8"))
        return cls(
            weights=[float(w) for w in data["weights"]],
            intercept=float(data["intercept"]),
            threshold=float(data["threshold"]),
            feature_names=tuple(data["feature_names"]),
        )
