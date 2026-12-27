"""Safety utilities: PII/secret redaction and prompt-injection defense."""

from hiresense.safety.injection import (
    InjectionCheckResult,
    detect_prompt_injection,
    wrap_untrusted_text,
)
from hiresense.safety.redaction import (
    RedactingLogFilter,
    redact_data,
    redact_text,
    strip_contact_fields,
)

__all__ = [
    "InjectionCheckResult",
    "RedactingLogFilter",
    "detect_prompt_injection",
    "redact_data",
    "redact_text",
    "strip_contact_fields",
    "wrap_untrusted_text",
]
