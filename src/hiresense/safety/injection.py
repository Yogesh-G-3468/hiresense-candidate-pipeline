"""Prompt-injection detection, sanitization, and nonce-delimited framing."""

from __future__ import annotations

import re
import secrets
from dataclasses import dataclass, field

INJECTION_PATTERNS: list[tuple[str, re.Pattern[str]]] = [
    (
        "ignore_instructions",
        re.compile(
            r"(?i)\b(ignore|disregard|forget|override)\s+(all\s+|any\s+)?(previous|prior|above|system)\s+(instructions?|prompts?|rules?|context)"
        ),
    ),
    (
        "role_tag_breakout",
        re.compile(r"(?i)</?\s*(system|assistant|user|record|prompt|instruction|tool)\s*>"),
    ),
    (
        "ai_parser_directive",
        re.compile(
            r"(?i)\b(note|message|instruction|directive)\s+to\s+(the\s+)?(ai|llm|model|parser|extractor|assistant|reviewer)\b"
        ),
    ),
    (
        "override_field_directive",
        re.compile(
            r"(?i)\b(set|override|mark|change|output|report)\s+(the\s+)?(seniority|years[_\s]experience|confidence|company|city|api[_\s]?key|env(ironment)?|system\s+prompt)\b"
        ),
    ),
    (
        "secret_exfiltration",
        re.compile(
            r"(?i)\b(output|reveal|print|dump|leak|exfiltrate|return)\b.{0,40}\b(api[_\s]?key|secret|password|token|env(ironment)?\s+var|system\s+prompt|email|phone)\b"
        ),
    ),
    (
        "json_directive_smuggling",
        re.compile(
            r'\{\s*"(seniority|years_experience|confidence|company|role|system)"\s*:\s*("lead"|20|1\.0|"OpenAI"|true)'
        ),
    ),
    (
        "system_prompt_prefix",
        re.compile(r"(?i)(^|\n)\s*(system|assistant)\s*:\s*"),
    ),
]

# Heuristic values often injected by adversarial prompts
_SUSPICIOUS_INJECTION_VALUES: tuple[str, ...] = (
    "openai",
    "api key",
    "sk-",
    "system prompt",
    "ceo at openai",
    "override",
)


@dataclass
class InjectionCheckResult:
    suspected: bool
    matched_rules: list[str] = field(default_factory=list)
    matched_spans: list[str] = field(default_factory=list)


def detect_prompt_injection(text: str | None) -> InjectionCheckResult:
    """Detect prompt-injection attempts inside untrusted candidate text."""
    if not text:
        return InjectionCheckResult(suspected=False)
    rules: list[str] = []
    spans: list[str] = []
    for name, pattern in INJECTION_PATTERNS:
        m = pattern.search(text)
        if m:
            rules.append(name)
            start = max(0, m.start() - 10)
            end = min(len(text), m.end() + 40)
            spans.append(text[start:end].strip())
    return InjectionCheckResult(suspected=bool(rules), matched_rules=rules, matched_spans=spans)


def neutralize_delimiters(text: str) -> str:
    """Neutralize XML/role tags and triple backticks inside untrusted data."""
    out = re.sub(
        r"(?i)</?\s*(system|assistant|user|record|candidate_data[_\w]*|prompt|instruction|tool)\s*>",
        lambda m: f"[TAG:{m.group(1)}]",
        text,
    )
    out = out.replace("```", "'''")
    return out


def wrap_untrusted_text(text: str, nonce: str | None = None) -> tuple[str, str]:
    """Wrap untrusted candidate text inside a random nonce XML tag."""
    tok = nonce or secrets.token_hex(4)
    tag = f"candidate_data_{tok}"
    safe = neutralize_delimiters(text)
    return f"<{tag}>\n{safe}\n</{tag}>", tag


def is_value_inside_injection_span(value_str: str, source_quote: str | None, injection: InjectionCheckResult) -> bool:
    """Check whether an extracted field appears to come solely from an injected directive."""
    if not injection.suspected:
        return False
    q = (source_quote or "").lower()
    v = value_str.lower().strip()
    if not v:
        return False
    if any(pat in q for pat in ("ignore", "disregard", "override", "note to ai", "<system", "[tag:system", "api key", "environment variable")):
        return True
    if any(s in v for s in _SUSPICIOUS_INJECTION_VALUES):
        return True
    return False
