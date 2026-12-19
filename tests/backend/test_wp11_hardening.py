"""
PROTEA WP-11 Production Platform Hardening Tests
Verifies:
  1. Alembic database migration upgrade/downgrade schema lifecycle
  2. HMAC-SHA256 Bearer auth, tampered/expired rejection (401), RBAC & impersonation blocks (403)
  3. Two-person separation (L3 scientific_reviewer vs distinct L4 release_engineer)
  4. Serialized SQLite BEGIN IMMEDIATE + immutable JSONL audit ledger export
  5. Request size limits (413), sliding-window rate limiting (429), and BIEL retry/DLQ/lease recovery
"""

from __future__ import annotations

import os
import sqlite3
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor

import pytest
from fastapi.testclient import TestClient

from ai.bifm.governance import ModelGovernanceRegistry
from packages.biological_contracts import MaturityLevel
from services.api.biological_execution.jobs import JobManager
from services.api.core.security import issue_bearer_token, verify_bearer_token
from services.api.main import app


def test_wp11_alembic_upgrade_and_downgrade():
    from alembic import command
    from alembic.config import Config

    with tempfile.TemporaryDirectory() as tmp:
        db_file = os.path.join(tmp, "test_alembic.db")
        old_env = os.environ.get("DATABASE_URL")
        os.environ["DATABASE_URL"] = f"sqlite:///{db_file}"
        try:
            cfg = Config("alembic.ini")
            command.upgrade(cfg, "head")
            conn = sqlite3.connect(db_file)
            tables = {r[0] for r in conn.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall()}
            conn.close()
            assert {
                "biel_jobs",
                "biel_dead_letter_jobs",
                "biel_artifacts",
                "governance_state",
                "governance_events",
                "scientific_investigations",
            }.issubset(tables)
            command.downgrade(cfg, "base")
            conn2 = sqlite3.connect(db_file)
            rem = {r[0] for r in conn2.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall()}
            conn2.close()
            assert "biel_jobs" not in rem
        finally:
            if old_env is None:
                os.environ.pop("DATABASE_URL", None)
            else:
                os.environ["DATABASE_URL"] = old_env


def test_wp11_auth_rbac_impersonation_and_two_person_separation():
    tok_res = issue_bearer_token("Dr.Researcher", "researcher", ttl_seconds=300)
    tok_rev = issue_bearer_token("Dr.SciReviewer", "scientific_reviewer", ttl_seconds=300)
    tok_eng = issue_bearer_token("Ops.ReleaseEng", "release_engineer", ttl_seconds=300)
    tok_same_as_rev = issue_bearer_token("Dr.SciReviewer", "release_engineer", ttl_seconds=300)
    tok_exp = issue_bearer_token("Dr.Old", "scientific_reviewer", ttl_seconds=-10)

    p = verify_bearer_token(tok_rev)
    assert p.user_id == "Dr.SciReviewer" and p.role == "scientific_reviewer"

    # Tampered signature fails
    tampered = tok_rev[:-3] + ("AAA" if not tok_rev.endswith("AAA") else "BBB")
    with pytest.raises(Exception):
        verify_bearer_token(tampered)
    with pytest.raises(Exception):
        verify_bearer_token(tok_exp)

    client = TestClient(app)

    # Enforce auth dynamically
    old_auth = os.environ.get("PROTEA_ENFORCE_AUTH")
    os.environ["PROTEA_ENFORCE_AUTH"] = "true"
    try:
        # Missing Bearer -> 401
        r_unauth = client.post(
            "/api/v1/platform/governance/promote",
            json={
                "model_id": "graphsage_string_v1",
                "target_level": "L3",
                "approved_by": "Fake",
                "rationale": "Missing token test",
            },
        )
        assert r_unauth.status_code == 401

        # Researcher trying to promote -> 403
        r_role = client.post(
            "/api/v1/platform/governance/promote",
            headers={"Authorization": f"Bearer {tok_res}"},
            json={
                "model_id": "graphsage_string_v1",
                "target_level": "L3",
                "approved_by": "Dr.Researcher",
                "reviewer_role": "researcher",
                "rationale": "Insufficient role test",
            },
        )
        assert r_role.status_code == 403

        # Impersonation attempt: token is Dr.SciReviewer but payload claims approved_by=AdminBoss -> 403
        r_imp = client.post(
            "/api/v1/platform/governance/promote",
            headers={"Authorization": f"Bearer {tok_rev}"},
            json={
                "model_id": "graphsage_string_v1",
                "target_level": "L3",
                "approved_by": "AdminBoss",
                "reviewer_role": "scientific_reviewer",
                "rationale": "Impersonation attempt",
                "evidence_tier": "independent_empirical_validation",
            },
        )
        assert r_imp.status_code == 403

        # Valid L3 scientific review by Dr.SciReviewer -> 200
        r_l3 = client.post(
            "/api/v1/platform/governance/promote",
            headers={"Authorization": f"Bearer {tok_rev}"},
            json={
                "model_id": "graphsage_string_v1",
                "target_level": "L3",
                "approved_by": "Dr.SciReviewer",
                "reviewer_role": "scientific_reviewer",
                "rationale": "Valid WP-08/10 empirical check",
                "evidence_tier": "independent_empirical_validation",
                "dataset_version": "STRING_v12.0",
                "benchmark_version": "wp08_v1",
            },
        )
        assert r_l3.status_code == 200

        # Same user cannot self-approve L4 even with release_engineer token -> 403 two-person rule
        r_self_l4 = client.post(
            "/api/v1/platform/governance/promote",
            headers={"Authorization": f"Bearer {tok_same_as_rev}"},
            json={
                "model_id": "graphsage_string_v1",
                "target_level": "L4",
                "approved_by": "Dr.SciReviewer",
                "reviewer_role": "release_engineer",
                "rationale": "Self-approval attempt",
                "evidence_tier": "independent_empirical_validation",
                "dataset_version": "STRING_v12.0",
                "benchmark_version": "wp08_v1",
            },
        )
        assert r_self_l4.status_code == 403

        # Distinct release_engineer -> L4 succeeds, then rollback back to L2 cleanly
        r_l4 = client.post(
            "/api/v1/platform/governance/promote",
            headers={"Authorization": f"Bearer {tok_eng}"},
            json={
                "model_id": "graphsage_string_v1",
                "target_level": "L4",
                "approved_by": "Ops.ReleaseEng",
                "reviewer_role": "release_engineer",
                "rationale": "Dual-signoff release approval",
                "evidence_tier": "independent_empirical_validation",
                "dataset_version": "STRING_v12.0",
                "benchmark_version": "wp08_v1",
            },
        )
        assert r_l4.status_code == 200

        # Rollback back to L3 then L2
        client.post(
            "/api/v1/platform/governance/rollback",
            headers={"Authorization": f"Bearer {tok_eng}"},
            json={"model_id": "graphsage_string_v1", "approved_by": "Ops.ReleaseEng", "rationale": "Test cleanup 1"},
        )
        client.post(
            "/api/v1/platform/governance/rollback",
            headers={"Authorization": f"Bearer {tok_eng}"},
            json={"model_id": "graphsage_string_v1", "approved_by": "Ops.ReleaseEng", "rationale": "Test cleanup 2"},
        )
        r_exp = client.get("/api/v1/platform/governance/audit/export")
        assert r_exp.status_code == 200
        assert r_exp.json()["chain_intact"] is True
        assert os.path.exists(r_exp.json()["ledger_path"])
    finally:
        if old_auth is None:
            os.environ.pop("PROTEA_ENFORCE_AUTH", None)
        else:
            os.environ["PROTEA_ENFORCE_AUTH"] = old_auth


def test_wp11_concurrent_governance_transactions_and_jsonl():
    with tempfile.TemporaryDirectory() as tmp:
        dbp = os.path.join(tmp, "conc_gov.db")
        gov = ModelGovernanceRegistry(db_path=dbp)

        def _worker(idx: int):
            target = "graphsage_string_v1" if idx % 2 == 0 else "unified_bifm_v1"
            try:
                gov.promote_maturity(
                    target,
                    MaturityLevel.L3_INDEPENDENTLY_VALIDATED,
                    approved_by=f"Reviewer_{idx}",
                    rationale=f"Concurrent audit {idx}",
                    evidence_tier="independent_empirical_validation",
                    dataset_version="STRING_v12.0",
                    benchmark_version="wp08_v1",
                )
            except ValueError:
                pass

        with ThreadPoolExecutor(max_workers=4) as ex:
            list(ex.map(_worker, range(8)))

        chk = gov.verify_audit_chain()
        assert chk["chain_intact"] is True
        exp = gov.export_immutable_audit_ledger()
        assert exp["chain_intact"] is True
        assert exp["event_count"] >= 2


def test_wp11_request_size_and_rate_limit_middleware():
    client = TestClient(app)
    old_max = os.environ.get("PROTEA_MAX_BODY_BYTES")
    old_rpm = os.environ.get("PROTEA_RATE_LIMIT_PER_MIN")
    try:
        os.environ["PROTEA_MAX_BODY_BYTES"] = "64"
        r_big = client.post("/api/v1/bifm/predict-interaction", json={"protein_a": "BRAF" * 30, "protein_b": "MAP2K1"})
        assert r_big.status_code == 413

        os.environ["PROTEA_MAX_BODY_BYTES"] = str(2 * 1024 * 1024)
        os.environ["PROTEA_RATE_LIMIT_PER_MIN"] = "3"
        statuses = [client.get("/api/v1/platform/taxonomy").status_code for _ in range(5)]
        assert 429 in statuses
    finally:
        if old_max is None:
            os.environ.pop("PROTEA_MAX_BODY_BYTES", None)
        else:
            os.environ["PROTEA_MAX_BODY_BYTES"] = old_max
        if old_rpm is None:
            os.environ.pop("PROTEA_RATE_LIMIT_PER_MIN", None)
        else:
            os.environ["PROTEA_RATE_LIMIT_PER_MIN"] = old_rpm


def test_wp11_job_retry_and_dead_letter_queue():
    with tempfile.TemporaryDirectory() as tmp:
        jm = JobManager(db_path=os.path.join(tmp, "jobs.db"))
        attempts_seen = {"count": 0}

        def _flaky_then_fail(_payload, _cb):
            attempts_seen["count"] += 1
            raise RuntimeError("Simulated worker crash")

        job = jm.submit("test_flaky", {"x": 1}, _flaky_then_fail, max_retries=2)
        for _ in range(40):
            cur = jm.get_job(job.job_id)
            if cur and cur.status.value in ("failed", "completed"):
                break
            time.sleep(0.05)

        final_job = jm.get_job(job.job_id)
        assert final_job is not None and final_job.status.value == "failed"
        assert attempts_seen["count"] == 3  # 1 initial + 2 retries
        dlq = jm.list_dead_letter_jobs()
        assert len(dlq) == 1
        assert dlq[0]["job_id"] == job.job_id
        assert dlq[0]["attempts"] == 3


def test_wp07_to_10_canonical_registry_and_external_reports():
    import json

    with open("models/registry.json", "r", encoding="utf-8") as rf:
        reg = json.load(rf)
    assert len(reg["models"]) == 8
    for mid, entry in reg["models"].items():
        assert entry["maturity_level"] == "L2"
        assert entry["release_approved"] is False
        assert os.path.exists(f"models/model_cards/{mid}.json")

    with open("benchmarks/reports/wp08_independent_biological_validation.json", "r", encoding="utf-8") as f8:
        r8 = json.load(f8)["manifest"]["metrics"]
    assert r8["saii_unbound_experimental_docking"]["top5_acceptable_success_rate"] == 1.0
    assert r8["pim5_pim7_holdout_proteins_and_assay_stratified"]["cluster_overlap_count"] == 0
    assert r8["bioplex_293t_external_physical_ppi"]["overlap_with_string_2000_training_edges"] == 0

    with open("benchmarks/reports/wp09_causal_and_experimental_validation.json", "r", encoding="utf-8") as f9:
        r9 = json.load(f9)["manifest"]["metrics"]
    assert r9["edale_v2_event_sourced_chronological_replay"]["future_perturbation_invariant"] is True
    assert r9["cpie_b_lincs_l1000_empirical_perturbations"]["track2_primary_target_disjoint"]["cpie_b_empirical_gbt"]["auroc"] > 0.60

