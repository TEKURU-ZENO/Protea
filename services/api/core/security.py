"""
PROTEA API Security, Authentication, Key Rotation, Revocation, OIDC & RBAC (WP-11 / WP-29 / WP-31)
Implements signed HMAC-SHA256 Bearer tokens with `kid` key rotation & JTI revocation,
hardened OIDC/JWKS RS256 verification via `services.api.core.oidc`, tenant/owner tracking, and RBAC.
"""

from __future__ import annotations

import base64
import hashlib
import hmac
import json
import os
import threading
import time
import uuid
from dataclasses import dataclass
from typing import Dict, FrozenSet, Optional, Tuple

from fastapi import HTTPException, Request

from services.api.core.oidc import (
    OIDC_ALLOWED_ALGORITHMS,
    clear_jwks_cache,
    validate_tenant_id,
    verify_oidc_token,
)

ALLOWED_ROLES: FrozenSet[str] = frozenset(
    {"researcher", "scientific_reviewer", "release_engineer", "admin"}
)
# Explicit dev-only fallback secret; production startup blocks unconditionally if unset or short.
_DEV_FALLBACK_SECRET = "protea-dev-only-hmac-secret-change-in-prod"  # nosec B105

_REVOKED_LOCK = threading.Lock()
_REVOKED_JTIS: Dict[str, float] = {}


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


def _hmac_keyring() -> Tuple[str, Dict[str, bytes]]:
    """
    Supports HMAC signing key rotation via `PROTEA_AUTH_KEYS_JSON` (`{"kid1": "secret1", ...}`)
    and `PROTEA_AUTH_ACTIVE_KID`. Falls back cleanly to single `default` key using `_auth_secret()`.
    """
    raw = os.getenv("PROTEA_AUTH_KEYS_JSON", "").strip()
    if raw:
        parsed = json.loads(raw)
        if not isinstance(parsed, dict) or not parsed:
            raise RuntimeError("PROTEA_AUTH_KEYS_JSON must be a non-empty JSON object.")
        env = os.getenv("ENVIRONMENT", "development").lower()
        ring: Dict[str, bytes] = {}
        for k, v in parsed.items():
            s = str(v).strip()
            if env == "production" and len(s) < 24:
                raise RuntimeError(
                    f"Key '{k}' must be at least 24 characters in production."
                )
            ring[str(k)] = s.encode("utf-8")
        active = (
            os.getenv("PROTEA_AUTH_ACTIVE_KID", "").strip() or sorted(ring.keys())[-1]
        )
        if active not in ring:
            raise RuntimeError(
                f"Active kid '{active}' not present in PROTEA_AUTH_KEYS_JSON."
            )
        return active, ring
    return "default", {"default": _auth_secret()}


def revoke_token(jti: str, exp: Optional[float] = None) -> None:
    """Marks a JWT ID (`jti`) as revoked until expiry (or +24h default)."""
    clean_jti = str(jti).strip()
    if not clean_jti:
        return
    with _REVOKED_LOCK:
        _REVOKED_JTIS[clean_jti] = (
            float(exp) if exp is not None else (time.time() + 86400.0)
        )


def is_token_revoked(jti: Optional[str]) -> bool:
    if not jti:
        return False
    now = time.time()
    with _REVOKED_LOCK:
        expired = [k for k, v in _REVOKED_JTIS.items() if v < now]
        for k in expired:
            del _REVOKED_JTIS[k]
        return str(jti) in _REVOKED_JTIS


def clear_revoked_tokens() -> None:
    with _REVOKED_LOCK:
        _REVOKED_JTIS.clear()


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
    tenant_id: str = "default"
    jti: str = ""
    auth_method: str = "hmac"


def issue_bearer_token(
    user_id: str,
    role: str,
    ttl_seconds: int = 3600,
    tenant_id: str = "default",
    kid: Optional[str] = None,
    jti: Optional[str] = None,
) -> str:
    clean_uid = user_id.strip()
    clean_role = role.strip()
    clean_tenant = validate_tenant_id(tenant_id)
    if not clean_uid or clean_role not in ALLOWED_ROLES:
        raise ValueError(
            f"Invalid subject '{user_id}' or role '{role}'. Allowed: {sorted(ALLOWED_ROLES)}"
        )
    active_kid, ring = _hmac_keyring()
    chosen_kid = kid or active_kid
    if chosen_kid not in ring:
        raise ValueError(f"Signing key '{chosen_kid}' not configured.")
    token_jti = jti or f"jti-{uuid.uuid4().hex[:16]}"
    now = int(time.time())
    header = _b64url_encode(
        json.dumps({"alg": "HS256", "typ": "JWT", "kid": chosen_kid}).encode("utf-8")
    )
    payload = _b64url_encode(
        json.dumps(
            {
                "sub": clean_uid,
                "role": clean_role,
                "tenant_id": clean_tenant,
                "jti": token_jti,
                "iat": now,
                "exp": now + int(ttl_seconds),
            }
        ).encode("utf-8")
    )
    signing_input = f"{header}.{payload}".encode("ascii")
    sig = hmac.new(ring[chosen_kid], signing_input, hashlib.sha256).digest()
    return f"{header}.{payload}.{_b64url_encode(sig)}"


def verify_bearer_token(token: str) -> Principal:
    parts = token.strip().split(".")
    if len(parts) != 3:
        raise HTTPException(status_code=401, detail="Malformed Bearer token.")
    header_b64, payload_b64, sig_b64 = parts
    try:
        header = json.loads(_b64url_decode(header_b64).decode("utf-8"))
        actual_sig = _b64url_decode(sig_b64)
        payload = json.loads(_b64url_decode(payload_b64).decode("utf-8"))
    except (ValueError, UnicodeDecodeError, json.JSONDecodeError):
        raise HTTPException(status_code=401, detail="Invalid token encoding.")

    if not isinstance(header, dict) or not isinstance(payload, dict):
        raise HTTPException(status_code=401, detail="Invalid token JSON object.")

    alg = str(header.get("alg", "")).strip().upper()
    if alg in OIDC_ALLOWED_ALGORITHMS:
        oidc_claims = verify_oidc_token(
            token=token.strip(),
            header=header,
            allowed_roles=ALLOWED_ROLES,
            is_revoked_fn=is_token_revoked,
        )
        return Principal(
            user_id=oidc_claims["user_id"],
            role=oidc_claims["role"],
            authenticated=True,
            tenant_id=oidc_claims["tenant_id"],
            jti=oidc_claims["jti"],
            auth_method=oidc_claims["auth_method"],
        )
    if alg != "HS256":
        raise HTTPException(
            status_code=401, detail=f"Unsupported token algorithm '{alg}'."
        )

    signing_input = f"{header_b64}.{payload_b64}".encode("ascii")
    _, ring = _hmac_keyring()
    kid = header.get("kid")
    if kid is not None and not isinstance(kid, str):
        raise HTTPException(status_code=401, detail="Malformed token key identifier.")
    if kid:
        if kid not in ring:
            raise HTTPException(status_code=401, detail=f"Unknown signing key '{kid}'.")
        candidate_keys = [ring[kid]]
    else:
        candidate_keys = list(ring.values())

    if not candidate_keys or not any(
        hmac.compare_digest(
            actual_sig, hmac.new(key, signing_input, hashlib.sha256).digest()
        )
        for key in candidate_keys
    ):
        raise HTTPException(status_code=401, detail="Invalid token signature.")

    exp = payload.get("exp")
    if not isinstance(exp, (int, float)) or time.time() > float(exp):
        raise HTTPException(status_code=401, detail="Bearer token expired.")

    jti = str(payload.get("jti", "")).strip()
    if is_token_revoked(jti):
        raise HTTPException(status_code=401, detail="Bearer token has been revoked.")

    raw_sub = payload.get("sub")
    raw_role = payload.get("role")
    sub = raw_sub.strip() if isinstance(raw_sub, str) else ""
    role = raw_role.strip() if isinstance(raw_role, str) else ""
    if not sub or role not in ALLOWED_ROLES:
        raise HTTPException(status_code=401, detail="Token subject or role invalid.")

    if "tenant_id" in payload:
        tenant = validate_tenant_id(payload.get("tenant_id"))
    elif os.getenv("PROTEA_REQUIRE_TENANT", "false").lower() in ("1", "true", "yes"):
        raise HTTPException(
            status_code=401, detail="Token missing required tenant_id claim."
        )
    else:
        tenant = "default"

    return Principal(
        user_id=sub,
        role=role,
        authenticated=True,
        tenant_id=tenant,
        jti=jti,
        auth_method="hmac",
    )


def assert_resource_access(
    principal: Optional[Principal],
    owner_id: Optional[str],
    tenant_id: Optional[str] = None,
) -> None:
    """
    Enforces owner/tenant isolation when auth is active:
      - `admin` and `scientific_reviewer` have cross-owner read/audit visibility within tenant (admin globally).
      - `researcher` / `release_engineer` cannot access another owner's or tenant's private jobs/artifacts.
    """
    if principal is None:
        return
    if principal.role == "admin":
        return
    if tenant_id and principal.tenant_id and tenant_id != principal.tenant_id:
        raise HTTPException(
            status_code=403,
            detail="Cross-tenant access forbidden.",
        )
    if principal.role == "scientific_reviewer":
        return
    if owner_id and owner_id != principal.user_id:
        raise HTTPException(
            status_code=403,
            detail="Resource owned by another user.",
        )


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


__all__ = [
    "ALLOWED_ROLES",
    "Principal",
    "assert_resource_access",
    "auth_enforcement_enabled",
    "clear_jwks_cache",
    "clear_revoked_tokens",
    "extract_principal",
    "is_token_revoked",
    "issue_bearer_token",
    "revoke_token",
    "validate_tenant_id",
    "verify_bearer_token",
]
