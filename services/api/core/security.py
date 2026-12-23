"""
PROTEA API Security, Authentication, Key Rotation, Revocation, OIDC & RBAC (WP-11 / WP-29)
Implements signed HMAC-SHA256 Bearer tokens with `kid` key rotation & JTI revocation,
optional OIDC/JWKS RS256 token verification, tenant/owner principal tracking, and RBAC.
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
from typing import Any, Dict, FrozenSet, Optional, Tuple
from urllib.parse import urlparse

import httpx

from fastapi import HTTPException, Request

ALLOWED_ROLES: FrozenSet[str] = frozenset(
    {"researcher", "scientific_reviewer", "release_engineer", "admin"}
)
_DEV_FALLBACK_SECRET = "protea-dev-only-hmac-secret-change-in-prod"

_REVOKED_LOCK = threading.Lock()
_REVOKED_JTIS: Dict[str, float] = {}
_JWKS_CACHE_LOCK = threading.Lock()
_JWKS_CACHE: Dict[str, Tuple[float, Dict[str, Any]]] = {}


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
    clean_tenant = (tenant_id or "default").strip() or "default"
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


def _load_oidc_jwks() -> Dict[str, Any]:
    raw_json = os.getenv("PROTEA_OIDC_JWKS_JSON", "").strip()
    if raw_json:
        return json.loads(raw_json)
    url = os.getenv("PROTEA_OIDC_JWKS_URL", "").strip()
    if not url:
        return {}
    parsed = urlparse(url)
    if parsed.scheme not in ("https", "http") or not parsed.netloc:
        raise HTTPException(status_code=401, detail="Invalid OIDC JWKS URL scheme.")
    now = time.time()
    with _JWKS_CACHE_LOCK:
        cached = _JWKS_CACHE.get(url)
        if cached and (now - cached[0]) < 300.0:
            return cached[1]
    resp = httpx.get(url, timeout=3.0)
    resp.raise_for_status()
    jwks = resp.json()
    with _JWKS_CACHE_LOCK:
        _JWKS_CACHE[url] = (now, jwks)
    return jwks


def _verify_oidc_rs256(token: str, header: Dict[str, Any]) -> Principal:
    import jwt

    jwks = _load_oidc_jwks()
    keys = jwks.get("keys", []) if isinstance(jwks, dict) else []
    if not keys:
        raise HTTPException(status_code=401, detail="OIDC JWKS not configured.")
    kid = header.get("kid")
    matched = [k for k in keys if (kid is None or k.get("kid") == kid)]
    if not matched:
        raise HTTPException(status_code=401, detail="Unknown OIDC signing kid.")

    issuer = os.getenv("PROTEA_OIDC_ISSUER", "").strip() or None
    audience = os.getenv("PROTEA_OIDC_AUDIENCE", "").strip() or None
    last_err: Optional[Exception] = None
    for jwk_dict in matched:
        try:
            pub_key = jwt.algorithms.RSAAlgorithm.from_jwk(json.dumps(jwk_dict))
            decode_kwargs: Dict[str, Any] = {
                "algorithms": ["RS256"],
                "options": {
                    "verify_aud": audience is not None,
                    "verify_iss": issuer is not None,
                },
            }
            if issuer:
                decode_kwargs["issuer"] = issuer
            if audience:
                decode_kwargs["audience"] = audience
            payload = jwt.decode(token, pub_key, **decode_kwargs)
            jti = str(payload.get("jti", "")).strip()
            if is_token_revoked(jti):
                raise HTTPException(
                    status_code=401, detail="Bearer token has been revoked."
                )
            sub = str(payload.get("sub", "")).strip()
            role = str(payload.get("role", "researcher")).strip()
            if role not in ALLOWED_ROLES:
                raise HTTPException(status_code=401, detail="OIDC role claim invalid.")
            tenant = str(payload.get("tenant_id", "default")).strip() or "default"
            if not sub:
                raise HTTPException(
                    status_code=401, detail="OIDC subject claim missing."
                )
            return Principal(
                user_id=sub,
                role=role,
                authenticated=True,
                tenant_id=tenant,
                jti=jti,
                auth_method="oidc_rs256",
            )
        except HTTPException:
            raise
        except Exception as exc:
            last_err = exc
    raise HTTPException(status_code=401, detail=f"Invalid OIDC token: {last_err}")


def verify_bearer_token(token: str) -> Principal:
    parts = token.strip().split(".")
    if len(parts) != 3:
        raise HTTPException(status_code=401, detail="Malformed Bearer token.")
    header_b64, payload_b64, sig_b64 = parts
    try:
        header = json.loads(_b64url_decode(header_b64).decode("utf-8"))
        actual_sig = _b64url_decode(sig_b64)
        payload = json.loads(_b64url_decode(payload_b64).decode("utf-8"))
    except Exception:
        raise HTTPException(status_code=401, detail="Invalid token encoding.")

    alg = str(header.get("alg", "HS256")).upper()
    if alg == "RS256":
        return _verify_oidc_rs256(token.strip(), header)
    if alg != "HS256":
        raise HTTPException(
            status_code=401, detail=f"Unsupported token algorithm '{alg}'."
        )

    signing_input = f"{header_b64}.{payload_b64}".encode("ascii")
    _, ring = _hmac_keyring()
    kid = header.get("kid")
    candidate_keys = (
        [ring[kid]] if (kid and kid in ring) else ([] if kid else list(ring.values()))
    )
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

    sub = str(payload.get("sub", "")).strip()
    role = str(payload.get("role", "")).strip()
    tenant = str(payload.get("tenant_id", "default")).strip() or "default"
    if not sub or role not in ALLOWED_ROLES:
        raise HTTPException(status_code=401, detail="Token subject or role invalid.")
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
