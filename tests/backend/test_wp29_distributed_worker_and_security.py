"""
WP-29: Distributed BIEL Worker, Multi-Tenant Ownership Isolation, Key Rotation, Revocation & OIDC/JWKS Tests.
"""

from __future__ import annotations

import json
import os
import sqlite3
import subprocess
import sys
import tempfile

import jwt
import pytest
from cryptography.hazmat.primitives.asymmetric import rsa
from fastapi import HTTPException
from fastapi.testclient import TestClient

from services.api.biological_execution.artifacts import ArtifactStore, artifact_store
from services.api.biological_execution.jobs import JobManager
from services.api.core.security import (
    clear_revoked_tokens,
    issue_bearer_token,
    revoke_token,
    verify_bearer_token,
)
from services.api.main import app


def test_wp29_hmac_key_rotation_and_revocation():
    clear_revoked_tokens()
    old_keys = os.environ.get("PROTEA_AUTH_KEYS_JSON")
    old_active = os.environ.get("PROTEA_AUTH_ACTIVE_KID")
    try:
        os.environ["PROTEA_AUTH_KEYS_JSON"] = json.dumps(
            {
                "k2026_01": "protea-rotation-secret-key-01-alpha",
                "k2026_02": "protea-rotation-secret-key-02-beta",
            }
        )
        os.environ["PROTEA_AUTH_ACTIVE_KID"] = "k2026_01"
        tok_k1 = issue_bearer_token("Dr.Alice", "researcher", tenant_id="lab_genomics")

        # Rotate active signing key to k2026_02 while k2026_01 remains trusted for verification
        os.environ["PROTEA_AUTH_ACTIVE_KID"] = "k2026_02"
        tok_k2 = issue_bearer_token("Dr.Bob", "researcher", tenant_id="lab_genomics")

        p1 = verify_bearer_token(tok_k1)
        p2 = verify_bearer_token(tok_k2)
        assert p1.user_id == "Dr.Alice" and p1.tenant_id == "lab_genomics"
        assert p2.user_id == "Dr.Bob" and p2.jti != p1.jti

        # Retire k2026_01 completely -> tok_k1 immediately fails with HTTPException(401)
        os.environ["PROTEA_AUTH_KEYS_JSON"] = json.dumps(
            {"k2026_02": "protea-rotation-secret-key-02-beta"}
        )
        with pytest.raises(HTTPException) as exc_retired:
            verify_bearer_token(tok_k1)
        assert exc_retired.value.status_code == 401
        assert "Unknown signing key" in str(exc_retired.value.detail)
        assert verify_bearer_token(tok_k2).user_id == "Dr.Bob"

        # Revoke tok_k2 by jti -> immediate 401
        revoke_token(p2.jti)
        with pytest.raises(HTTPException) as exc_revoked:
            verify_bearer_token(tok_k2)
        assert exc_revoked.value.status_code == 401
        assert "revoked" in str(exc_revoked.value.detail).lower()
    finally:
        clear_revoked_tokens()
        if old_keys is None:
            os.environ.pop("PROTEA_AUTH_KEYS_JSON", None)
        else:
            os.environ["PROTEA_AUTH_KEYS_JSON"] = old_keys
        if old_active is None:
            os.environ.pop("PROTEA_AUTH_ACTIVE_KID", None)
        else:
            os.environ["PROTEA_AUTH_ACTIVE_KID"] = old_active


def test_wp29_oidc_jwks_rs256_verification():
    clear_revoked_tokens()
    priv = rsa.generate_private_key(public_exponent=65537, key_size=2048)
    pub_jwk = json.loads(jwt.algorithms.RSAAlgorithm.to_jwk(priv.public_key()))
    pub_jwk["kid"] = "oidc-rsa-1"
    pub_jwk["alg"] = "RS256"
    pub_jwk["use"] = "sig"

    old_jwks = os.environ.get("PROTEA_OIDC_JWKS_JSON")
    old_iss = os.environ.get("PROTEA_OIDC_ISSUER")
    old_aud = os.environ.get("PROTEA_OIDC_AUDIENCE")
    try:
        os.environ["PROTEA_OIDC_JWKS_JSON"] = json.dumps({"keys": [pub_jwk]})
        os.environ["PROTEA_OIDC_ISSUER"] = "https://auth.protea.example/"
        os.environ["PROTEA_OIDC_AUDIENCE"] = "protea-api"

        tok = jwt.encode(
            {
                "sub": "oidc_dr_lee",
                "role": "scientific_reviewer",
                "tenant_id": "tenant_bio",
                "iss": "https://auth.protea.example/",
                "aud": "protea-api",
                "jti": "oidc-jti-001",
                "exp": 9999999999,
            },
            priv,
            algorithm="RS256",
            headers={"kid": "oidc-rsa-1"},
        )
        principal = verify_bearer_token(tok)
        assert principal.user_id == "oidc_dr_lee"
        assert principal.role == "scientific_reviewer"
        assert principal.tenant_id == "tenant_bio"
        assert principal.auth_method == "oidc_rs256"

        # Revoking OIDC jti blocks it cleanly with HTTPException(401)
        revoke_token("oidc-jti-001")
        with pytest.raises(HTTPException) as exc_oidc_rev:
            verify_bearer_token(tok)
        assert exc_oidc_rev.value.status_code == 401
        assert "revoked" in str(exc_oidc_rev.value.detail).lower()
    finally:
        clear_revoked_tokens()
        if old_jwks is None:
            os.environ.pop("PROTEA_OIDC_JWKS_JSON", None)
        else:
            os.environ["PROTEA_OIDC_JWKS_JSON"] = old_jwks
        if old_iss is None:
            os.environ.pop("PROTEA_OIDC_ISSUER", None)
        else:
            os.environ["PROTEA_OIDC_ISSUER"] = old_iss
        if old_aud is None:
            os.environ.pop("PROTEA_OIDC_AUDIENCE", None)
        else:
            os.environ["PROTEA_OIDC_AUDIENCE"] = old_aud


def test_wp29_multi_owner_and_tenant_isolation_execution_routes():
    client = TestClient(app)
    old_auth = os.environ.get("PROTEA_ENFORCE_AUTH")
    os.environ["PROTEA_ENFORCE_AUTH"] = "true"
    try:
        tok_alice = issue_bearer_token("Dr.Alice", "researcher", tenant_id="lab_a")
        tok_bob_same_tenant = issue_bearer_token("Dr.Bob", "researcher", tenant_id="lab_a")
        tok_carol_other_tenant = issue_bearer_token("Dr.Carol", "scientific_reviewer", tenant_id="lab_b")
        tok_rev_same_tenant = issue_bearer_token("Dr.ReviewerA", "scientific_reviewer", tenant_id="lab_a")

        r_run = client.post(
            "/api/v1/execution/workflows/run",
            headers={"Authorization": f"Bearer {tok_alice}"},
            json={"workflow_name": "pathway_enrichment", "payload": {"genes": ["TP53", "MDM2", "CDKN1A"]}},
        )
        assert r_run.status_code == 200
        art = r_run.json()
        assert art["owner_id"] == "Dr.Alice"
        assert art["tenant_id"] == "lab_a"
        art_id = art["artifact_id"]

        # Same user -> 200
        assert client.get(f"/api/v1/execution/artifacts/{art_id}", headers={"Authorization": f"Bearer {tok_alice}"}).status_code == 200
        # Different researcher in same tenant -> 403
        assert client.get(f"/api/v1/execution/artifacts/{art_id}", headers={"Authorization": f"Bearer {tok_bob_same_tenant}"}).status_code == 403
        # Scientific reviewer in DIFFERENT tenant -> 403
        assert client.get(f"/api/v1/execution/artifacts/{art_id}", headers={"Authorization": f"Bearer {tok_carol_other_tenant}"}).status_code == 403
        # Scientific reviewer in SAME tenant -> 200 audit read
        assert client.get(f"/api/v1/execution/artifacts/{art_id}", headers={"Authorization": f"Bearer {tok_rev_same_tenant}"}).status_code == 200

        # Submit job as Alice -> Bob gets 403 on job status and cancel
        r_job = client.post(
            "/api/v1/execution/jobs",
            headers={"Authorization": f"Bearer {tok_alice}"},
            json={"workflow_name": "pathway_enrichment", "payload": {"genes": ["BRAF", "MAP2K1", "MAPK1"]}},
        )
        assert r_job.status_code == 200
        jid = r_job.json()["job_id"]
        assert r_job.json()["owner_id"] == "Dr.Alice"
        assert client.get(f"/api/v1/execution/jobs/{jid}", headers={"Authorization": f"Bearer {tok_bob_same_tenant}"}).status_code == 403
        assert client.post(f"/api/v1/execution/jobs/{jid}/cancel", headers={"Authorization": f"Bearer {tok_bob_same_tenant}"}).status_code == 403
        # Wait for local thread completion cleanly
        for _ in range(40):
            cur = client.get(f"/api/v1/execution/jobs/{jid}", headers={"Authorization": f"Bearer {tok_alice}"}).json()
            if cur["status"] in ("completed", "failed"):
                break
            import time
            time.sleep(0.05)
    finally:
        if old_auth is None:
            os.environ.pop("PROTEA_ENFORCE_AUTH", None)
        else:
            os.environ["PROTEA_ENFORCE_AUTH"] = old_auth


def test_wp29_external_worker_subprocess_crash_requeue_and_mutex():
    with tempfile.TemporaryDirectory() as tmp:
        db_file = os.path.join(tmp, "dist_jobs.db")
        art_dir = os.path.join(tmp, "dist_arts")

        # 1. API-side JobManager in external_worker=True mode ONLY persists QUEUED job (never runs locally)
        api_jm = JobManager(db_path=db_file, external_worker=True)
        job = api_jm.submit(
            workflow_name="pathway_enrichment",
            payload={"genes": ["EGFR", "GRB2", "SOS1", "KRAS"]},
            runner=lambda _p, _cb: None,  # unused by API in external worker mode
            owner_id="Dr.Dist",
            tenant_id="tenant_dist",
        )
        assert job.status.value == "queued"
        assert api_jm.get_job(job.job_id).status.value == "queued"

        # 2. Simulate crashed worker leaving an expired RUNNING lease -> startup / reclaim requeues cleanly!
        crashed_jm = JobManager(db_path=db_file, external_worker=True)
        claimed = crashed_jm.claim_next_job(worker_id="crashed-worker-1", lease_seconds=0.01)
        assert claimed is not None and claimed.job_id == job.job_id
        # Duplicate delivery mutex: second worker trying to claim while running gets None
        assert crashed_jm.claim_next_job(worker_id="healthy-worker-2", lease_seconds=30.0) is None

        conn = sqlite3.connect(db_file)
        conn.execute(
            "UPDATE biel_jobs SET lease_expires_at = '2020-01-01T00:00:00+00:00' WHERE job_id = ?;",
            (job.job_id,),
        )
        conn.commit()
        conn.close()

        reclaimed = crashed_jm.reclaim_expired_leases(requeue=True)
        assert job.job_id in reclaimed
        assert crashed_jm.get_job(job.job_id).status.value == "queued"

        # 3. Spawn genuine external OS subprocess worker to claim and complete the requeued job
        env = dict(os.environ)
        env["PYTHONPATH"] = os.path.abspath(".")
        proc = subprocess.run(
            [
                sys.executable,
                "-m",
                "services.api.biological_execution.worker",
                "--worker-id",
                "ext-proc-worker",
                "--db-path",
                db_file,
                "--artifacts-dir",
                art_dir,
                "--once",
            ],
            env=env,
            capture_output=True,
            text=True,
            timeout=60,
        )
        assert proc.returncode == 0, proc.stderr

        done = api_jm.get_job(job.job_id)
        assert done is not None
        assert done.status.value == "completed"
        assert done.worker_id == "ext-proc-worker"
        assert done.owner_id == "Dr.Dist"
        assert done.tenant_id == "tenant_dist"
        assert done.artifact_id is not None

        ext_store = ArtifactStore(base_dir=art_dir)
        art = ext_store.get(done.artifact_id)
        assert art is not None and ext_store.verify_integrity(art)
        assert art.owner_id == "Dr.Dist" and art.tenant_id == "tenant_dist"
