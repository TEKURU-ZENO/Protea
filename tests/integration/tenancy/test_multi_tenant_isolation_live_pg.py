"""
WP-35 Integration Tests (Multi-Tenant Isolation & Live /metrics on PostgreSQL):
Exercises real FastAPI endpoints + JWT RBAC + PostgreSQL persistence + Prometheus metrics.
"""

from __future__ import annotations

import os
import uuid

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import create_engine, text

from services.api.biological_execution import jobs as jobs_mod
from services.api.biological_execution.jobs import JobManager
from services.api.core.security import issue_bearer_token
from services.api.main import app


def _get_pg_url() -> str:
    return os.getenv(
        "TEST_DATABASE_URL",
        os.getenv("DATABASE_URL", "postgresql://protea_user:dev_only_change_me@localhost:5432/protea"),
    )


def _pg_ready() -> bool:
    try:
        eng = create_engine(_get_pg_url(), pool_pre_ping=True)
        with eng.connect() as conn:
            conn.execute(text("SELECT 1;"))
        return True
    except Exception:
        return False


def test_wp35_multi_tenant_isolation_and_metrics_with_live_pg(monkeypatch):
    if os.getenv("PROTEA_REQUIRE_LIVE_INFRA") == "1":
        assert _pg_ready(), "PostgreSQL unreachable while PROTEA_REQUIRE_LIVE_INFRA=1"
    elif not _pg_ready():
        pytest.skip("Live PostgreSQL not running")

    pg_jm = JobManager(database_url=_get_pg_url(), external_worker=True)
    # Rebind live execution router job_manager cleanly for integration verification
    from services.api.routers import execution as exec_router
    from services.api.biological_execution import orchestrator as orch_mod

    monkeypatch.setattr(jobs_mod, "job_manager", pg_jm)
    monkeypatch.setattr(exec_router, "job_manager", pg_jm)
    monkeypatch.setattr(orch_mod, "job_manager", pg_jm)
    monkeypatch.setattr(orch_mod.execution_orchestrator, "job_manager", pg_jm, raising=False)

    monkeypatch.setenv("PROTEA_ENFORCE_AUTH", "true")
    client = TestClient(app)
    tok_t1_a = issue_bearer_token("res-alpha-1", role="researcher", tenant_id="tenant-alpha")
    tok_t2_b = issue_bearer_token("res-beta-1", role="researcher", tenant_id="tenant-beta")
    tok_rev_alpha = issue_bearer_token("rev-alpha", role="scientific_reviewer", tenant_id="tenant-alpha")

    h_a = {"Authorization": f"Bearer {tok_t1_a}"}
    h_b = {"Authorization": f"Bearer {tok_t2_b}"}
    h_rev = {"Authorization": f"Bearer {tok_rev_alpha}"}

    res_sub = client.post(
        "/api/v1/execution/jobs",
        json={
            "workflow_name": "pathway_enrichment",
            "payload": {"genes": ["EGFR", "KRAS", "BRAF"], "fdr_threshold": 0.1},
            "idempotency_key": f"mt-{uuid.uuid4().hex[:8]}",
        },
        headers=h_a,
    )
    assert res_sub.status_code == 200
    jid = res_sub.json()["job_id"]
    assert res_sub.json()["tenant_id"] == "tenant-alpha"

    # Cross-tenant researcher MUST receive 403
    assert client.get(f"/api/v1/execution/jobs/{jid}", headers=h_b).status_code == 403
    assert client.post(f"/api/v1/execution/jobs/{jid}/cancel", headers=h_b).status_code == 403

    # Same-tenant reviewer can inspect
    assert client.get(f"/api/v1/execution/jobs/{jid}", headers=h_rev).status_code == 200

    # List jobs hides tenant-alpha jobs from tenant-beta
    list_b = client.get("/api/v1/execution/jobs", headers=h_b).json()["jobs"]
    assert all(j["job_id"] != jid for j in list_b)

    # /metrics must expose live BIEL distributed runtime gauges and counters
    met = client.get("/metrics")
    assert met.status_code == 200
    body = met.text
    for metric_name in (
        "biel_jobs_queued_total",
        "biel_jobs_running_total",
        "biel_dlq_jobs_total",
        "biel_jobs_submitted_total",
        "biel_artifact_writes_total",
    ):
        assert metric_name in body, f"Missing Prometheus metric '{metric_name}' on /metrics"
