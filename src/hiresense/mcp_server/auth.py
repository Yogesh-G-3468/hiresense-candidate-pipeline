"""Least-privilege RBAC for MCP agent callers (constant-time token verification)."""

from __future__ import annotations

import hmac
from dataclasses import dataclass

ROLE_PERMISSIONS: dict[str, frozenset[str]] = {
    "public": frozenset({"search:read", "freshness:read"}),
    "recruiter": frozenset({"search:read", "freshness:read", "corrections:propose"}),
    "hr_admin": frozenset({"search:read", "freshness:read", "corrections:propose", "pii:read"}),
}


@dataclass(frozen=True)
class CallerContext:
    caller_id: str
    role: str
    permissions: frozenset[str]

    @property
    def can_read_pii(self) -> bool:
        return "pii:read" in self.permissions

    @property
    def can_propose_correction(self) -> bool:
        return "corrections:propose" in self.permissions


def resolve_caller(
    *,
    token: str | None,
    token_map: dict[str, str],
    default_role: str = "public",
    caller_id: str | None = None,
) -> CallerContext:
    """Resolve authenticated caller context; default strictly to least privilege."""
    if token:
        for known_tok, role in token_map.items():
            if hmac.compare_digest(token.encode("utf-8"), known_tok.encode("utf-8")):
                safe_role = role if role in ROLE_PERMISSIONS else "public"
                return CallerContext(
                    caller_id=caller_id or f"token:{safe_role}",
                    role=safe_role,
                    permissions=ROLE_PERMISSIONS[safe_role],
                )
        # Invalid token MUST fail closed to least privilege (never elevate!)
        return CallerContext(
            caller_id=caller_id or "unauthenticated",
            role="public",
            permissions=ROLE_PERMISSIONS["public"],
        )

    safe_default = default_role if default_role in ROLE_PERMISSIONS else "public"
    return CallerContext(
        caller_id=caller_id or f"default:{safe_default}",
        role=safe_default,
        permissions=ROLE_PERMISSIONS[safe_default],
    )
