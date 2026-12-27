"""PII and secret redaction for LLM prompts, quarantine storage, and logs."""

from __future__ import annotations

import logging
import re
from typing import Any

# Emails (RFC-style)
EMAIL_RE = re.compile(r"\b[A-Za-z0-9._%+\-]+@[A-Za-z0-9.\-]+\.[A-Za-z]{2,}\b")

# Phone numbers (international + Indian + US fictional/real shapes; avoid matching years like 2024-2025)
PHONE_RE = re.compile(
    r"(?<!\w)(?:\+?\d{1,3}[\s.\-]?)?(?:\(\d{2,4}\)[\s.\-]?|\d{3}[\s.\-])\d{3,4}[\s.\-]?\d{3,4}(?!\w)"
)

# Common API keys / tokens / secrets
SECRET_PATTERNS: list[tuple[re.Pattern[str], str]] = [
    (re.compile(r"\bsk-[A-Za-z0-9_\-]{12,}\b"), "[REDACTED_SECRET]"),
    (re.compile(r"\bAKIA[0-9A-Z]{16}\b"), "[REDACTED_SECRET]"),
    (re.compile(r"\bAIza[0-9A-Za-z\-_]{20,}\b"), "[REDACTED_SECRET]"),
    (re.compile(r"\bghp_[A-Za-z0-9]{20,}\b"), "[REDACTED_SECRET]"),
    (re.compile(r"(?i)\bBearer\s+[A-Za-z0-9._\-]{16,}\b"), "Bearer [REDACTED_SECRET]"),
    (
        re.compile(r"(?i)\b(api[_\- ]?key|secret|password|token)\s*[:=]\s*['\"]?[^\s'\"]{8,}"),
        r"\1=[REDACTED_SECRET]",
    ),
]

CONTACT_KEYS: frozenset[str] = frozenset(
    {"email", "phone", "mobile", "telephone", "contact", "contact_email", "contact_phone"}
)


def redact_text(text: str | None) -> str:
    """Strip emails, phone numbers, and secrets from arbitrary text."""
    if not text:
        return ""
    out = EMAIL_RE.sub("[REDACTED_EMAIL]", text)
    for pattern, repl in SECRET_PATTERNS:
        out = pattern.sub(repl, out)
    # Match phone-like strings while preserving date ranges like 2019-2023
    def _phone_repl(match: re.Match[str]) -> str:
        s = match.group(0)
        digits = re.sub(r"\D", "", s)
        if len(digits) < 9:
            return s
        return "[REDACTED_PHONE]"

    out = PHONE_RE.sub(_phone_repl, out)
    return out


def strip_contact_fields(payload: dict[str, Any]) -> dict[str, Any]:
    """Return a copy of a record dict with contact keys removed and text fields redacted."""
    cleaned: dict[str, Any] = {}
    for k, v in payload.items():
        if k.lower() in CONTACT_KEYS:
            continue
        if isinstance(v, str):
            cleaned[k] = redact_text(v)
        elif isinstance(v, list):
            cleaned[k] = [redact_text(x) if isinstance(x, str) else x for x in v]
        elif isinstance(v, dict):
            cleaned[k] = strip_contact_fields(v)
        else:
            cleaned[k] = v
    return cleaned


def redact_data(obj: Any) -> Any:
    """Recursively redact strings and sensitive keys in logs/audit payloads."""
    if isinstance(obj, str):
        return redact_text(obj)
    if isinstance(obj, dict):
        out: dict[str, Any] = {}
        for k, v in obj.items():
            kl = str(k).lower()
            if kl in CONTACT_KEYS or kl in {"api_key", "authorization", "token", "secret", "password"}:
                out[k] = "[REDACTED]" if v not in (None, "") else v
            else:
                out[k] = redact_data(v)
        return out
    if isinstance(obj, list):
        return [redact_data(x) for x in obj]
    if isinstance(obj, tuple):
        return tuple(redact_data(x) for x in obj)
    return obj


class RedactingLogFilter(logging.Filter):
    """Logging filter ensuring emails, phones, and secrets never reach log sinks."""

    def filter(self, record: logging.LogRecord) -> bool:
        try:
            msg = record.getMessage()
            redacted = redact_text(msg)
            if redacted != msg:
                record.msg = redacted
                record.args = ()
        except Exception:
            record.msg = "[REDACTION_ERROR]"
            record.args = ()
        return True


def configure_safe_logging(level: int = logging.INFO) -> logging.Logger:
    """Attach RedactingLogFilter to the root hiresense logger."""
    logger = logging.getLogger("hiresense")
    logger.setLevel(level)
    if not any(isinstance(f, RedactingLogFilter) for f in logger.filters):
        logger.addFilter(RedactingLogFilter())
    if not logger.handlers:
        handler = logging.StreamHandler()
        handler.addFilter(RedactingLogFilter())
        handler.setFormatter(
            logging.Formatter("%(asctime)s %(levelname)s %(name)s: %(message)s")
        )
        logger.addHandler(handler)
    return logger
