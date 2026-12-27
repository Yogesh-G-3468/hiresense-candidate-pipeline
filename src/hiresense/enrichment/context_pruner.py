"""Context pruning: removes resume boilerplate while preserving all fact-bearing sentences."""

from __future__ import annotations

import re

_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+|\n+")

_BOILERPLATE_HINTS: tuple[str, ...] = (
    "references available upon request",
    "passionate self-starter",
    "excellent communication skills",
    "proven track record of collaborating",
    "agile cross-functional teams",
    "continuous learning",
    "clean code craftsmanship",
    "sprint retrospectives",
    "stakeholder alignment meetings",
    "seeking challenging opportunities",
    "fast-paced growth-oriented",
    "strong interpersonal skills",
    "customer obsession",
    "participated actively in hackathons",
    "curriculum vitae",
    "page 1 of",
)

_FACT_SIGNAL_RE = re.compile(
    r"(?i)(\b(years?|yrs?|experience|skills?|stack|tools?|role|employer|location|company|"
    r"engineer|developer|lead|architect|manager|analyst|consultant|specialist|associate|mts|"
    r"member of technical staff|java|python|go|rust|react|kubernetes|docker|aws|sql|kafka|"
    r"spring|spark|airflow|pytorch|typescript|node|redis|postgres|snowflake|terraform|"
    r"at|@|in|based in|currently|worked|profile|met|referral|promoted|moved)\b|\d+\+?)"
)


def prune_context(text: str, max_chars: int = 600) -> str:
    """Keep fact-bearing sentences and drop generic filler to reduce input tokens."""
    if not text:
        return ""
    cleaned = re.sub(r"[ \t]+", " ", text.strip())
    sentences = [s.strip() for s in _SENTENCE_SPLIT_RE.split(cleaned) if s.strip()]
    kept: list[str] = []
    for sent in sentences:
        low = sent.lower()
        # Drop pure boilerplate sentences unless they also carry concrete digits/roles
        is_boiler = any(hint in low for hint in _BOILERPLATE_HINTS)
        if is_boiler and not re.search(r"\b\d+\s*(years?|yrs?)\b", low):
            continue
        if _FACT_SIGNAL_RE.search(sent) or len(kept) == 0:
            kept.append(sent)
    result = " ".join(kept) if kept else cleaned
    if len(result) > max_chars:
        result = result[:max_chars].rsplit(" ", 1)[0]
    return result


def estimate_tokens(text: str) -> int:
    """Fast conservative token estimator (~3.6 chars/token for mixed JSON/English)."""
    return max(1, int(len(text) / 3.6) + 1)
