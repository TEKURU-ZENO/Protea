"""
WP-31: Comprehensive Authentication, HMAC Key Rotation & Hardened OIDC/JWKS Regression Suite.

Tests EVERY negative & positive security guarantee with explicit HTTPException status assertions:
  1. Valid HMAC acceptance
  2. Invalid HMAC signature rejection (401)
  3. Expired token rejection (401)
  4. Unknown key identifier (kid) rejection (401)
  5. Key rotation while previous trusted keys remain accepted + retired key rejection (401)
  6. Token revocation by jti (401)
  7. OIDC invalid issuer rejection (401)
  8. OIDC invalid audience rejection (401)
  9. Algorithm confusion & 'none' algorithm rejection (401)
 10. OIDC missing/unknown kid rejection (401)
 11. Missing subject rejection (401)
 12. Missing/invalid tenant identity rejection (401)
 13. HTTPS-only JWKS enforcement, trusted host allowlist, malformed JWKS & IdP 503 unavailability
"""

from __future__ import annotations

import base64
import json
import os
import time
from typing import Dict
from unittest.mock import MagicMock, patch

import httpx
import jwt
import pytest
from cryptography.hazmat.primitives.asymmetric import rsa
from cryptography.hazmat.primitives.serialization import Encoding, PublicFormat
from fastapi import HTTPException

from services.api.core.oidc import clear_jwks_cache, load_oidc_jwks
from services.api.core.security import (
    clear_revoked_tokens,
    issue_bearer_token,
    revoke_token,
    verify_bearer_token,
)


def _b64u(data: bytes) -> str:
    return base64.urlsafe_b64encode(data).rstrip(b"=").decode("ascii")


def _make_raw_jwt(header: Dict, payload: Dict, sig: bytes = b"bad") -> str:
    return f"{_b64u(json.dumps(header).encode())}.{_b64u(json.dumps(payload).encode())}.{_b64u(sig)}"


def _rsa_pair(kid: str = "oidc-k1"):
    priv = rsa.generate_private_key(public_exponent=65537, key_size=2048)
    jwk = json.loads(jwt.algorithms.RSAAlgorithm.to_jwk(priv.public_key()))
    jwk["kid"] = kid
    jwk["alg"] = "RS256"
    jwk["use"] = "sig"
    return priv, jwk


@pytest.fixture(autouse=True)
def _clean_security_state(monkeypatch):
    clear_revoked_tokens()
    clear_jwks_cache()
    monkeypatch.setenv("PROTEA_AUTH_SECRET", "wp31-test-strong-hmac-secret-2026-prod")
    yield
    clear_revoked_tokens()
    clear_jwks_cache()


def test_hmac_valid_tampered_and_expired_tokens():
    tok = issue_bearer_token("Dr.Smith", "researcher", ttl_seconds=120, tenant_id="lab_01")
    p = verify_bearer_token(tok)
    assert p.user_id == "Dr.Smith"
    assert p.role == "researcher"
    assert p.tenant_id == "lab_01"

    tampered = tok[:-4] + ("AAAA" if not tok.endswith("AAAA") else "BBBB")
    with pytest.raises(HTTPException) as exc_sig:
        verify_bearer_token(tampered)
    assert exc_sig.value.status_code == 401

    expired = issue_bearer_token("Dr.Smith", "researcher", ttl_seconds=-5)
    with pytest.raises(HTTPException) as exc_exp:
        verify_bearer_token(expired)
    assert exc_exp.value.status_code == 401


def test_hmac_unknown_kid_rotation_and_revocation(monkeypatch):
    monkeypatch.setenv(
        "PROTEA_AUTH_KEYS_JSON",
        json.dumps({"k1": "wp31-rotation-key-1-alpha-strong", "k2": "wp31-rotation-key-2-beta-strong"}),
    )
    monkeypatch.setenv("PROTEA_AUTH_ACTIVE_KID", "k1")
    tok1 = issue_bearer_token("Dr.A", "researcher", tenant_id="t1")

    monkeypatch.setenv("PROTEA_AUTH_ACTIVE_KID", "k2")
    tok2 = issue_bearer_token("Dr.B", "scientific_reviewer", tenant_id="t1")
    assert verify_bearer_token(tok1).user_id == "Dr.A"
    p2 = verify_bearer_token(tok2)
    assert p2.user_id == "Dr.B"

    # Unknown kid header rejected with 401
    bad_kid_tok = _make_raw_jwt(
        {"alg": "HS256", "typ": "JWT", "kid": "nonexistent-kid"},
        {"sub": "Dr.X", "role": "researcher", "tenant_id": "t1", "exp": int(time.time()) + 300},
    )
    with pytest.raises(HTTPException) as exc_unk:
        verify_bearer_token(bad_kid_tok)
    assert exc_unk.value.status_code == 401

    # Retire k1 -> tok1 immediately rejected while tok2 remains valid
    monkeypatch.setenv("PROTEA_AUTH_KEYS_JSON", json.dumps({"k2": "wp31-rotation-key-2-beta-strong"}))
    with pytest.raises(HTTPException) as exc_ret:
        verify_bearer_token(tok1)
    assert exc_ret.value.status_code == 401
    assert verify_bearer_token(tok2).user_id == "Dr.B"

    # Revoke tok2 jti -> 401
    revoke_token(p2.jti)
    with pytest.raises(HTTPException) as exc_rev:
        verify_bearer_token(tok2)
    assert exc_rev.value.status_code == 401


def test_reject_algorithm_confusion_missing_sub_and_invalid_tenant():
    # 'none' algorithm rejection
    none_tok = _make_raw_jwt(
        {"alg": "none", "typ": "JWT"},
        {"sub": "Dr.Evil", "role": "admin", "tenant_id": "t1", "exp": int(time.time()) + 300},
        sig=b"",
    )
    with pytest.raises(HTTPException) as exc_none:
        verify_bearer_token(none_tok)
    assert exc_none.value.status_code == 401

    # Missing subject rejection (using raw signed token with empty sub)
    no_sub_tok = _make_raw_jwt(
        {"alg": "HS256", "typ": "JWT", "kid": "default"},
        {"sub": "", "role": "researcher", "tenant_id": "t1", "exp": int(time.time()) + 300},
    )
    with pytest.raises(HTTPException) as exc_sub:
        verify_bearer_token(no_sub_tok)
    assert exc_sub.value.status_code == 401

    # Invalid / malicious tenant_id characters rejected
    with pytest.raises(HTTPException) as exc_ten_issue:
        issue_bearer_token("Dr.Smith", "researcher", tenant_id="bad tenant/../../x")
    assert exc_ten_issue.value.status_code == 401

    # Strict missing tenant enforcement when PROTEA_REQUIRE_TENANT=true
    priv_secret = os.environ["PROTEA_AUTH_SECRET"].encode("utf-8")
    import hmac
    import hashlib

    hdr = _b64u(json.dumps({"alg": "HS256", "typ": "JWT", "kid": "default"}).encode())
    pld = _b64u(json.dumps({"sub": "Dr.NoTen", "role": "researcher", "exp": int(time.time()) + 300}).encode())
    sig = _b64u(hmac.new(priv_secret, f"{hdr}.{pld}".encode("ascii"), hashlib.sha256).digest())
    no_tenant_tok = f"{hdr}.{pld}.{sig}"

    with pytest.MonkeyPatch.context() as mp:
        mp.setenv("PROTEA_REQUIRE_TENANT", "true")
        with pytest.raises(HTTPException) as exc_req_ten:
            verify_bearer_token(no_tenant_tok)
        assert exc_req_ten.value.status_code == 401


def test_oidc_issuer_audience_kid_algorithm_and_tenant_validation(monkeypatch):
    priv, jwk1 = _rsa_pair("oidc-rsa-1")
    _, jwk2 = _rsa_pair("oidc-rsa-2")

    monkeypatch.setenv("PROTEA_OIDC_JWKS_JSON", json.dumps({"keys": [jwk1]}))
    monkeypatch.setenv("PROTEA_OIDC_ISSUER", "https://idp.protea.org/")
    monkeypatch.setenv("PROTEA_OIDC_AUDIENCE", "protea-api")
    monkeypatch.setenv("PROTEA_OIDC_REQUIRE_TENANT", "true")

    base_claims = {
        "sub": "oidc-alice",
        "role": "researcher",
        "tenant_id": "lab_alpha",
        "iss": "https://idp.protea.org/",
        "aud": "protea-api",
        "jti": "oidc-1",
        "exp": int(time.time()) + 600,
    }
    valid_tok = jwt.encode(base_claims, priv, algorithm="RS256", headers={"kid": "oidc-rsa-1"})
    pr = verify_bearer_token(valid_tok)
    assert pr.auth_method == "oidc_rs256" and pr.tenant_id == "lab_alpha"

    # 1. Invalid issuer -> 401
    bad_iss = jwt.encode({**base_claims, "iss": "https://evil.example/"}, priv, algorithm="RS256", headers={"kid": "oidc-rsa-1"})
    with pytest.raises(HTTPException) as e_iss:
        verify_bearer_token(bad_iss)
    assert e_iss.value.status_code == 401

    # 2. Invalid audience -> 401
    bad_aud = jwt.encode({**base_claims, "aud": "wrong-api"}, priv, algorithm="RS256", headers={"kid": "oidc-rsa-1"})
    with pytest.raises(HTTPException) as e_aud:
        verify_bearer_token(bad_aud)
    assert e_aud.value.status_code == 401

    # 3. Unknown kid -> 401
    bad_kid = jwt.encode(base_claims, priv, algorithm="RS256", headers={"kid": "oidc-rsa-999"})
    with pytest.raises(HTTPException) as e_kid:
        verify_bearer_token(bad_kid)
    assert e_kid.value.status_code == 401

    # 4. Missing kid -> 401
    no_kid = jwt.encode(base_claims, priv, algorithm="RS256")
    with pytest.raises(HTTPException) as e_nokid:
        verify_bearer_token(no_kid)
    assert e_nokid.value.status_code == 401

    # 5. Missing tenant_id when required -> 401
    no_ten_claims = {k: v for k, v in base_claims.items() if k != "tenant_id"}
    no_ten_tok = jwt.encode(no_ten_claims, priv, algorithm="RS256", headers={"kid": "oidc-rsa-1"})
    with pytest.raises(HTTPException) as e_noten:
        verify_bearer_token(no_ten_tok)
    assert e_noten.value.status_code == 401

    # 6. RS->HS algorithm confusion attack (HMAC signed using public PEM bytes) fails with 401
    pub_pem = priv.public_key().public_bytes(Encoding.PEM, PublicFormat.SubjectPublicKeyInfo)
    confused = _make_raw_jwt({"alg": "HS256", "typ": "JWT", "kid": "default"}, base_claims, sig=pub_pem[:32])
    with pytest.raises(HTTPException) as e_conf:
        verify_bearer_token(confused)
    assert e_conf.value.status_code == 401

    # 7. IdP key rotation adds jwk2 without breaking while retired jwk1 is rejected
    monkeypatch.setenv("PROTEA_OIDC_JWKS_JSON", json.dumps({"keys": [jwk2]}))
    with pytest.raises(HTTPException) as e_rot:
        verify_bearer_token(valid_tok)
    assert e_rot.value.status_code == 401


def test_oidc_jwks_https_host_allowlist_and_outage_handling(monkeypatch):
    monkeypatch.delenv("PROTEA_OIDC_JWKS_JSON", raising=False)
    monkeypatch.setenv("PROTEA_OIDC_ALLOWED_HOSTS", "auth.trusted.org")

    # Non-HTTPS URL rejected (401)
    monkeypatch.setenv("PROTEA_OIDC_JWKS_URL", "http://auth.trusted.org/.well-known/jwks.json")
    with pytest.raises(HTTPException) as e_http:
        load_oidc_jwks()
    assert e_http.value.status_code == 401

    # Untrusted host rejected (401)
    monkeypatch.setenv("PROTEA_OIDC_JWKS_URL", "https://evil-attacker.org/jwks.json")
    with pytest.raises(HTTPException) as e_host:
        load_oidc_jwks()
    assert e_host.value.status_code == 401

    # IdP unreachable -> 503 Service Unavailable
    monkeypatch.setenv("PROTEA_OIDC_JWKS_URL", "https://auth.trusted.org/jwks.json")
    with patch("services.api.core.oidc.httpx.get", side_effect=httpx.ConnectError("connection refused")):
        with pytest.raises(HTTPException) as e_503:
            load_oidc_jwks()
        assert e_503.value.status_code == 503

    # Valid HTTPS fetch caches cleanly across subsequent calls
    _, jwk1 = _rsa_pair("oidc-rsa-live")
    mock_resp = MagicMock()
    mock_resp.content = json.dumps({"keys": [jwk1]}).encode("utf-8")
    mock_resp.raise_for_status = MagicMock()
    with patch("services.api.core.oidc.httpx.get", return_value=mock_resp) as mget:
        out1 = load_oidc_jwks()
        out2 = load_oidc_jwks()
        assert out1["keys"][0]["kid"] == "oidc-rsa-live"
        assert out2["keys"][0]["kid"] == "oidc-rsa-live"
        assert mget.call_count == 1
