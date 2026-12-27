"""Pairwise ER feature engineering including conflict penalties and name rarity (TF weighting)."""

from __future__ import annotations

import math
from collections import Counter

from rapidfuzz import fuzz
from rapidfuzz.distance import JaroWinkler

from hiresense.er.blocking import ERRecord
from hiresense.er.normalizers import NICKNAME_TO_CANON

FEATURE_NAMES: tuple[str, ...] = (
    "exact_email",
    "email_local_match",
    "email_local_jw",
    "email_conflict",
    "exact_phone",
    "phone_conflict",
    "name_jw",
    "name_token_sort",
    "name_initial_match",
    "name_exact_full",
    "first_name_conflict",
    "name_rarity_score",
    "city_exact",
    "city_conflict",
    "company_exact",
    "company_conflict",
    "company_sim",
    "title_sim",
    "skills_jaccard",
    "years_close",
)


class PairFeatureExtractor:
    """Computes interpretable pairwise features with term-frequency rarity adjustments."""

    def __init__(self, records: list[ERRecord]) -> None:
        self.total = max(1, len(records))
        self.name_counts = Counter(r.name_full_norm for r in records if r.name_full_norm)
        self.last_counts = Counter(r.last_norm for r in records if r.last_norm)

    def _rarity(self, name_full: str, last_norm: str, any_initial: bool) -> float:
        """Higher score for rare FULL names; cap strictly when either record uses only an initial."""
        if not any_initial and name_full and self.name_counts[name_full] > 0:
            freq = self.name_counts[name_full] / self.total
            idf = -math.log(max(freq, 1e-6))
            return max(0.0, min(1.0, idf / 8.5))
        if last_norm and self.last_counts[last_norm] > 0:
            # Initial-only match (e.g. "S. Bose") represents many distinct first names -> cap rarity!
            freq = self.last_counts[last_norm] / self.total
            idf = -math.log(max(freq, 1e-6))
            return max(0.0, min(0.35, idf / 12.0))
        return 0.0

    def compute(self, a: ERRecord, b: ERRecord) -> list[float]:
        # Email features
        both_email = bool(a.email_norm and b.email_norm)
        exact_email = 1.0 if (both_email and a.email_norm == b.email_norm) else 0.0
        email_local_match = (
            1.0
            if (a.email_local and b.email_local and a.email_local == b.email_local and len(a.email_local) >= 5)
            else 0.0
        )
        email_local_jw = (
            float(JaroWinkler.similarity(a.email_local, b.email_local))
            if (a.email_local and b.email_local)
            else 0.0
        )
        # Critical homonym guardrail: two DIFFERENT email local parts (not just corporate domain alias!)
        email_conflict = (
            1.0 if (both_email and exact_email == 0.0 and email_local_match == 0.0) else 0.0
        )
        # Also catch one-sided email embedding a clearly DIFFERENT first name (e.g. "sneha_bose48@" vs "Sarah Bose")
        # while honoring nicknames ("bob"->"robert"), typos, and initial-prefix emails ("sbose@")!
        if email_conflict == 0.0 and not both_email and (a.email_local or b.email_local):
            el = a.email_local if a.email_local else b.email_local
            other = b if a.email_local else a
            if other.first_canon and not other.first_is_initial and other.last_norm:
                pos = el.find(other.last_norm)
                if pos >= 3:
                    el_first = "".join(ch for ch in el[:pos] if ch.isalpha())
                    if len(el_first) >= 3:
                        el_first_canon = NICKNAME_TO_CANON.get(el_first, el_first)
                        if (
                            el_first_canon != other.first_canon
                            and float(JaroWinkler.similarity(el_first_canon, other.first_canon)) < 0.78
                        ):
                            email_conflict = 1.0

        # Phone features
        both_phone = bool(a.phone_norm and b.phone_norm)
        exact_phone = 1.0 if (both_phone and a.phone_norm == b.phone_norm) else 0.0
        phone_conflict = 1.0 if (both_phone and exact_phone == 0.0) else 0.0

        # Name features (initials must NOT count as exact full-name match or rare full name!)
        any_initial = a.first_is_initial or b.first_is_initial
        if a.name_full_norm and b.name_full_norm:
            name_jw = float(JaroWinkler.similarity(a.name_full_norm, b.name_full_norm))
            name_token_sort = float(fuzz.token_sort_ratio(a.name_full_norm, b.name_full_norm)) / 100.0
            name_exact_full = 1.0 if (not any_initial and a.name_full_norm == b.name_full_norm) else 0.0
        else:
            name_jw = 0.0
            name_token_sort = 0.0
            name_exact_full = 0.0

        both_full_first = bool(a.first_canon and b.first_canon and not a.first_is_initial and not b.first_is_initial)
        first_name_conflict = (
            1.0
            if (both_full_first and float(JaroWinkler.similarity(a.first_canon, b.first_canon)) < 0.72)
            else 0.0
        )

        name_initial_match = (
            1.0
            if (
                a.first_canon
                and b.first_canon
                and a.last_norm
                and b.last_norm
                and a.last_norm == b.last_norm
                and a.first_canon[0] == b.first_canon[0]
                and any_initial
            )
            else 0.0
        )
        rarity = self._rarity(
            a.name_full_norm if a.name_full_norm == b.name_full_norm else "",
            a.last_norm if a.last_norm == b.last_norm else "",
            any_initial=any_initial,
        )

        # Location features
        both_city = bool(a.city_norm and b.city_norm)
        city_exact = 1.0 if (both_city and a.city_norm == b.city_norm) else 0.0
        city_conflict = 1.0 if (both_city and a.city_norm != b.city_norm) else 0.0

        # Company features (already alias-normalized!)
        both_comp = bool(a.company_norm and b.company_norm)
        if both_comp:
            company_exact = 1.0 if a.company_norm.lower() == b.company_norm.lower() else 0.0
            company_sim = (
                1.0
                if company_exact == 1.0
                else float(fuzz.token_set_ratio(a.company_norm.lower(), b.company_norm.lower())) / 100.0
            )
            company_conflict = 1.0 if (company_exact == 0.0 and company_sim < 0.6) else 0.0
        else:
            company_exact = 0.0
            company_sim = 0.0
            company_conflict = 0.0

        # Title features
        title_sim = (
            float(fuzz.token_set_ratio(a.title_norm.lower(), b.title_norm.lower())) / 100.0
            if (a.title_norm and b.title_norm)
            else 0.0
        )

        # Skills Jaccard
        if a.skills_norm and b.skills_norm:
            inter = len(a.skills_norm & b.skills_norm)
            union = len(a.skills_norm | b.skills_norm)
            skills_jaccard = inter / union if union else 0.0
        else:
            skills_jaccard = 0.0

        # Years of experience proximity
        if a.years_exp is not None and b.years_exp is not None:
            diff = abs(a.years_exp - b.years_exp)
            years_close = 1.0 if diff <= 1.0 else (0.5 if diff <= 2.5 else 0.0)
        else:
            years_close = 0.0

        return [
            exact_email,
            email_local_match,
            email_local_jw,
            email_conflict,
            exact_phone,
            phone_conflict,
            name_jw,
            name_token_sort,
            name_initial_match,
            name_exact_full,
            first_name_conflict,
            rarity,
            city_exact,
            city_conflict,
            company_exact,
            company_conflict,
            company_sim,
            title_sim,
            skills_jaccard,
            years_close,
        ]

    def feature_dict(self, feats: list[float]) -> dict[str, float]:
        return {k: round(v, 4) for k, v in zip(FEATURE_NAMES, feats, strict=True)}
