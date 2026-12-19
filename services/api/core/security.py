"""
PROTEA API Security, Authentication, & Role-Based Access Control (WP-11)
Implements signed HMAC-SHA256 Bearer tokens, role verification, and
server-derived principal extraction for governance & execution routes.
"""

from __future__ import annotations

import base64
import hashlib
import hmac
import json
import os
import time
from dataclasses import dataclass
from typing import FrozenSet, Optional

from fastapi import HTTPException, Request

ALLOWED_ROLES: FrozenSet[str] = frozenset(
    {"researcher", "scientific_reviewer", "release_engineer", "admin"}
)
_DEV_FALLBACK_SECRET = "protea-dev-only-hmac-secret-change-in-prod"


def _auth_secret() -> bytes:
    env = os.getenv("ENVIRONMENT", "development").lower()
    secret = os.getenv("PROTEA_AUTH_SECRET", "").strip()
    if env == "production" and (
        not secret or secret == _DEV_FALLBACK_SECRET or len(secret) < 24
    ):
        raise RuntimeError(
            "Production startup blocked: PROTEA_AUTH_SECRET must be a strong >=24-char secret."
        )
    return (secret or _DEV_FALLBACK_SECRET).encode("utf-8")


def auth_enforcement_enabled() -> bool:
    if os.getenv("ENVIRONMENT", "development").lower() == "production":
        return True
    return os.getenv("PROTEA_ENFORCE_AUTH", "false").lower() in ("1", "true", "yes")


def _b64url_encode(data: bytes) -> str:
    return base64.urlsafe_b64encode(data).rstrip(b"=").decode("ascii")


def _b64url_decode(s: str) -> bytes:
    pad = "=" * (-len(s) % 4)
    return base64.urlsafe_b64decode(s + pad)


@dataclass(frozen=True)
class Principal:
    user_id: str
    role: str
    authenticated: bool = True


def issue_bearer_token(user_id: str, role: str, ttl_seconds: int = 3600) -> str:
    clean_uid = user_id.strip()
    clean_role = role.strip()
    if not clean_uid or clean_role not in ALLOWED_ROLES:
        raise ValueError(
            f"Invalid subject '{user_id}' or role '{role}'. Allowed: {sorted(ALLOWED_ROLES)}"
        )
    now = int(time.time())
    header = _b64url_encode(json.dumps({"alg": "HS256", "typ": "JWT"}).encode("utf-8"))
    payload = _b64url_encode(
        json.dumps(
            {
                "sub": clean_uid,
                "role": clean_role,
                "iat": now,
                "exp": now + int(ttl_seconds),
            }
        ).encode("utf-8")
    )
    signing_input = f"{header}.{payload}".encode("ascii")
    sig = hmac.new(_auth_secret(), signing_input, hashlib.sha256).digest()
    return f"{header}.{payload}.{_b64url_encode(sig)}"


def verify_bearer_token(token: str) -> Principal:
    parts = token.strip().split(".")
    if len(parts) != 3:
        raise HTTPException(status_code=401, detail="Malformed Bearer token.")
    header_b64, payload_b64, sig_b64 = parts
    signing_input = f"{header_b64}.{payload_b64}".encode("ascii")
    expected_sig = hmac.new(_auth_secret(), signing_input, hashlib.sha256).digest()
    try:
        actual_sig = _b64url_decode(sig_b64)
        payload = json.loads(_b64url_decode(payload_b64).decode("utf-8"))
    except Exception:
        raise HTTPException(status_code=401, detail="Invalid token encoding.")

    if not hmac.compare_digest(actual_sig, expected_sig):
        raise HTTPException(status_code=401, detail="Invalid token signature.")

    exp = payload.get("exp")
    if not isinstance(exp, (int, float)) or time.time() > float(exp):
        raise HTTPException(status_code=401, detail="Bearer token expired.")

    sub = str(payload.get("sub", "")).strip()
    role = str(payload.get("role", "")).strip()
    if not sub or role not in ALLOWED_ROLES:
        raise HTTPException(status_code=401, detail="Token subject or role invalid.")
    return Principal(user_id=sub, role=role, authenticated=True)


def extract_principal(
    request: Optional[Request], required_roles: Optional[FrozenSet[str]] = None
) -> Optional[Principal]:
    """
    Extracts and verifies Bearer token when supplied (or whenever auth is enforced).
    If Bearer header IS present, enforces signature, expiry, and RBAC strictly.
    """
    auth_header = (
        request.headers.get("Authorization", "") if request is not None else ""
    )
    if auth_header:
        if not auth_header.startswith("Bearer "):
            raise HTTPException(
                status_code=401, detail="Authorization header must use Bearer scheme."
            )
        principal = verify_bearer_token(auth_header[7:])
        if (
            required_roles
            and principal.role not in required_roles
            and principal.role != "admin"
        ):
            raise HTTPException(
                status_code=403,
                detail=f"Role '{principal.role}' lacks permission; required one of {sorted(required_roles)}.",
            )
        return principal

    if auth_enforcement_enabled():
        raise HTTPException(
            status_code=401, detail="Missing Bearer authorization token."
        )
    return None
