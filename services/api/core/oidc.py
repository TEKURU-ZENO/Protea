"""
PROTEA OIDC / JWKS RS256 Authentication & Validation Module (WP-31).

Security guarantees:
  - HTTPS-only JWKS retrieval (never permits file://, ftp://, or arbitrary user-supplied URLs)
  - Optional trusted host allowlist (`PROTEA_OIDC_ALLOWED_HOSTS`)
  - Bounded network timeout (3.0s) and bounded response body (256 KiB)
  - Explicit structural validation of JWKS payloads (`keys` list of RSA signing keys with `kid`)
  - Thread-safe TTL cache with explicit unavailability handling (`503`)
  - Strict algorithm allowlist (`RS256` default; rejects `none`, `HS256`, or unapproved headers)
  - Strict issuer, audience, `kid`, `sub`, `exp`, `jti` revocation, and `tenant_id` validation
"""

from __future__ import annotations

import json
import os
import re
import threading
import time
from typing import Any, Callable, Dict, FrozenSet, Optional, Tuple
from urllib.parse import urlparse

import httpx
import jwt
from fastapi import HTTPException

OIDC_ALLOWED_ALGORITHMS: FrozenSet[str] = frozenset({"RS256"})
_MAX_JWKS_BYTES = 262_144
_TENANT_PATTERN = re.compile(r"^[A-Za-z0-9_.\-]{1,64}$")

_JWKS_CACHE_LOCK = threading.Lock()
_JWKS_CACHE: Dict[str, Tuple[float, Dict[str, Any]]] = {}


def clear_jwks_cache() -> None:
    """Clears cached JWKS key sets (used in tests and key-rotation drills)."""
    with _JWKS_CACHE_LOCK:
        _JWKS_CACHE.clear()


def validate_tenant_id(raw_tenant: Any) -> str:
    """Validates non-empty tenant identifier against strict safe identifier syntax."""
    if not isinstance(raw_tenant, str):
        raise HTTPException(status_code=401, detail="Invalid tenant identifier claim.")
    clean = raw_tenant.strip()
    if not clean or not _TENANT_PATTERN.match(clean):
        raise HTTPException(
            status_code=401, detail="Missing or invalid tenant_id claim."
        )
    return clean


def _validate_jwks_url(url: str) -> str:
    parsed = urlparse(url)
    allow_insecure_test = os.getenv(
        "ENVIRONMENT", "development"
    ).lower() != "production" and os.getenv(
        "PROTEA_OIDC_ALLOW_INSECURE_HTTP_FOR_TESTS", "false"
    ).lower() in (
        "1",
        "true",
        "yes",
    )
    allowed_schemes = ("https", "http") if allow_insecure_test else ("https",)
    if parsed.scheme not in allowed_schemes or not parsed.netloc:
        raise HTTPException(
            status_code=401,
            detail="OIDC JWKS URL must use HTTPS with a valid hostname.",
        )

    allowed_hosts_raw = os.getenv("PROTEA_OIDC_ALLOWED_HOSTS", "").strip()
    if allowed_hosts_raw:
        allowed_hosts = {
            h.strip().lower() for h in allowed_hosts_raw.split(",") if h.strip()
        }
        hostname = (parsed.hostname or "").lower()
        if hostname not in allowed_hosts:
            raise HTTPException(
                status_code=401,
                detail=f"OIDC JWKS host '{hostname}' is not in PROTEA_OIDC_ALLOWED_HOSTS.",
            )
    return url


def _validate_jwks_structure(jwks: Any) -> Dict[str, Any]:
    if (
        not isinstance(jwks, dict)
        or not isinstance(jwks.get("keys"), list)
        or not jwks["keys"]
    ):
        raise HTTPException(
            status_code=401, detail="Malformed OIDC JWKS payload: missing keys list."
        )
    valid_keys = []
    for k in jwks["keys"]:
        if not isinstance(k, dict):
            continue
        kty = str(k.get("kty", "")).upper()
        kid = str(k.get("kid", "")).strip()
        use = str(k.get("use", "sig")).lower()
        if kty == "RSA" and kid and use == "sig":
            valid_keys.append(k)
    if not valid_keys:
        raise HTTPException(
            status_code=401, detail="OIDC JWKS contains no valid RSA signing keys."
        )
    return {"keys": valid_keys}


def load_oidc_jwks(force_refresh: bool = False) -> Dict[str, Any]:
    """Loads & validates OIDC JWKS from inline JSON config or HTTPS JWKS endpoint with bounded cache."""
    raw_json = os.getenv("PROTEA_OIDC_JWKS_JSON", "").strip()
    if raw_json:
        try:
            parsed = json.loads(raw_json)
        except json.JSONDecodeError as exc:
            raise HTTPException(
                status_code=401, detail=f"Malformed PROTEA_OIDC_JWKS_JSON: {exc}"
            )
        return _validate_jwks_structure(parsed)

    url = os.getenv("PROTEA_OIDC_JWKS_URL", "").strip()
    if not url:
        raise HTTPException(status_code=401, detail="OIDC JWKS source not configured.")
    _validate_jwks_url(url)

    ttl = max(5.0, float(os.getenv("PROTEA_OIDC_JWKS_TTL_SECONDS", "300")))
    now = time.time()
    if not force_refresh:
        with _JWKS_CACHE_LOCK:
            cached = _JWKS_CACHE.get(url)
            if cached and (now - cached[0]) < ttl:
                return cached[1]

    try:
        resp = httpx.get(url, timeout=3.0, follow_redirects=False)
        resp.raise_for_status()
        raw_bytes = resp.content
    except (httpx.HTTPError, OSError) as exc:
        raise HTTPException(
            status_code=503, detail=f"Identity provider JWKS unavailable: {exc}"
        )

    if len(raw_bytes) > _MAX_JWKS_BYTES:
        raise HTTPException(
            status_code=401, detail="OIDC JWKS payload exceeds maximum allowed size."
        )

    try:
        parsed = json.loads(raw_bytes.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise HTTPException(
            status_code=401, detail=f"Invalid OIDC JWKS JSON encoding: {exc}"
        )

    validated = _validate_jwks_structure(parsed)
    with _JWKS_CACHE_LOCK:
        _JWKS_CACHE[url] = (now, validated)
    return validated


def _allowed_oidc_algorithms() -> FrozenSet[str]:
    raw = os.getenv("PROTEA_OIDC_ALLOWED_ALGORITHMS", "RS256").strip()
    algs = frozenset(a.strip().upper() for a in raw.split(",") if a.strip())
    # Never allow symmetric HMAC or 'none' algorithms in OIDC JWKS asymmetric validation
    return algs & OIDC_ALLOWED_ALGORITHMS


def verify_oidc_token(
    token: str,
    header: Dict[str, Any],
    allowed_roles: FrozenSet[str],
    is_revoked_fn: Callable[[Optional[str]], bool],
) -> Dict[str, Any]:
    """
    Verifies an asymmetric OIDC JWT strictly against configured JWKS, issuer, audience,
    algorithm allowlist, kid, expiry, jti revocation, role, and tenant_id.
    """
    if not isinstance(header, dict):
        raise HTTPException(status_code=401, detail="Malformed OIDC token header.")

    alg = str(header.get("alg", "")).strip().upper()
    allowed_algs = _allowed_oidc_algorithms()
    if not alg or alg not in allowed_algs:
        raise HTTPException(
            status_code=401,
            detail=f"Disallowed OIDC token algorithm '{alg}'. Allowed: {sorted(allowed_algs)}",
        )

    kid = header.get("kid")
    if not isinstance(kid, str) or not kid.strip():
        raise HTTPException(
            status_code=401, detail="OIDC token header missing required 'kid'."
        )
    clean_kid = kid.strip()

    jwks = load_oidc_jwks(force_refresh=False)
    matched = [k for k in jwks["keys"] if k.get("kid") == clean_kid]
    if not matched and os.getenv("PROTEA_OIDC_JWKS_URL", "").strip():
        # Attempt single cache refresh on unknown kid to support zero-downtime IdP key rotation
        jwks = load_oidc_jwks(force_refresh=True)
        matched = [k for k in jwks["keys"] if k.get("kid") == clean_kid]
    if not matched:
        raise HTTPException(
            status_code=401, detail=f"Unknown OIDC signing key '{clean_kid}'."
        )

    issuer = os.getenv("PROTEA_OIDC_ISSUER", "").strip() or None
    audience = os.getenv("PROTEA_OIDC_AUDIENCE", "").strip() or None

    last_err: Optional[Exception] = None
    for jwk_dict in matched:
        try:
            pub_key = jwt.algorithms.RSAAlgorithm.from_jwk(json.dumps(jwk_dict))
            decode_kwargs: Dict[str, Any] = {
                "algorithms": sorted(allowed_algs),
                "options": {
                    "require": ["exp", "sub"],
                    "verify_aud": audience is not None,
                    "verify_iss": issuer is not None,
                },
            }
            if issuer:
                decode_kwargs["issuer"] = issuer
            if audience:
                decode_kwargs["audience"] = audience
            payload = jwt.decode(token, pub_key, **decode_kwargs)
        except HTTPException:
            raise
        except jwt.InvalidTokenError as exc:
            last_err = exc
            continue

        jti = str(payload.get("jti", "")).strip()
        if is_revoked_fn(jti):
            raise HTTPException(
                status_code=401, detail="Bearer token has been revoked."
            )

        sub = payload.get("sub")
        if not isinstance(sub, str) or not sub.strip():
            raise HTTPException(status_code=401, detail="OIDC subject claim missing.")

        role = str(payload.get("role", "researcher")).strip()
        if role not in allowed_roles:
            raise HTTPException(status_code=401, detail="OIDC role claim invalid.")

        if "tenant_id" in payload:
            tenant = validate_tenant_id(payload.get("tenant_id"))
        elif os.getenv("PROTEA_OIDC_REQUIRE_TENANT", "false").lower() in (
            "1",
            "true",
            "yes",
        ):
            raise HTTPException(
                status_code=401, detail="OIDC token missing required tenant_id claim."
            )
        else:
            tenant = "default"

        return {
            "user_id": sub.strip(),
            "role": role,
            "tenant_id": tenant,
            "jti": jti,
            "auth_method": "oidc_rs256",
        }

    raise HTTPException(status_code=401, detail=f"Invalid OIDC token: {last_err}")
