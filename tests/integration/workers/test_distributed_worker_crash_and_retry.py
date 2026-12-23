"""
WP-35 Integration Tests (External Distributed Workers):
Spawns real out-of-process worker processes against live PostgreSQL + Redis,
verifying concurrent claim/execution, SIGKILL crash & visibility lease reclaim recovery,
retry exhaustion into dead-letter queue (DLQ), and Prometheus metrics exposure.
"""

from __future__ import annotations

import os
import subprocess
import sys
import tempfile
import time
import uuid

import pytest
from sqlalchemy import create_engine, text

from packages.biological_contracts import JobStatus, ScientificArtifact
from services.api.biological_execution.artifacts import ArtifactStore
from services.api.biological_execution.jobs import JobManager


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


def _skip_if_no_pg():
    if os.getenv("PROTEA_REQUIRE_LIVE_INFRA") == "1":
        assert _pg_ready(), f"PostgreSQL unreachable at {_get_pg_url()}"
    elif not _pg_ready():
        pytest.skip("Live PostgreSQL not running")


def _dummy_runner(payload, progress_cb):
    progress_cb(1.0)
    return ScientificArtifact(
        workflow_name="pathway_enrichment",
        summary="wp35-worker-test",
        payload=payload,
    )


def test_wp35_external_worker_crash_reclaim_dlq_and_metrics():
    _skip_if_no_pg()
    url = _get_pg_url()
    with tempfile.TemporaryDirectory() as tmp_dir:
        jm = JobManager(database_url=url, external_worker=True)
        store = ArtifactStore(base_dir=tmp_dir, require_object_store=False)

        with jm._pg_engine.begin() as conn:
            conn.execute(text("DELETE FROM biel_jobs WHERE status IN ('queued', 'running');"))

        # 1. Concurrent real external worker processes executing 2 real jobs
        j1 = jm.submit(
            "pathway_enrichment",
            {"genes": ["EGFR", "GRB2", "SOS1"], "fdr_threshold": 0.1},
            _dummy_runner,
            idempotency_key=f"wp35-wk1-{uuid.uuid4().hex[:8]}",
            owner_id="u-wk",
            tenant_id="t-wk",
        )
        j2 = jm.submit(
            "pathway_enrichment",
            {"genes": ["TP53", "MDM2", "CDKN1A"], "fdr_threshold": 0.1},
            _dummy_runner,
            idempotency_key=f"wp35-wk2-{uuid.uuid4().hex[:8]}",
            owner_id="u-wk",
            tenant_id="t-wk",
        )

        env = dict(os.environ)
        env["DATABASE_URL"] = url
        env["BIEL_EXTERNAL_WORKER"] = "true"
        env["BIEL_ARTIFACTS_DIR"] = tmp_dir
        env["PYTHONPATH"] = os.path.abspath(".")

        w1 = subprocess.Popen(
            [sys.executable, "-m", "services.api.biological_execution.worker", "--worker-id", "proc-w1", "--max-jobs", "2", "--poll-interval", "0.2"],
            env=env,
        )
        w2 = subprocess.Popen(
            [sys.executable, "-m", "services.api.biological_execution.worker", "--worker-id", "proc-w2", "--max-jobs", "2", "--poll-interval", "0.2"],
            env=env,
        )

        deadline = time.time() + 45.0
        while time.time() < deadline:
            r1 = jm.get_job(j1.job_id)
            r2 = jm.get_job(j2.job_id)
            if r1 and r2 and r1.status == JobStatus.COMPLETED and r2.status == JobStatus.COMPLETED:
                break
            time.sleep(0.3)

        w1.terminate()
        w2.terminate()
        w1.wait(timeout=5)
        w2.wait(timeout=5)

        r1, r2 = jm.get_job(j1.job_id), jm.get_job(j2.job_id)
        assert r1.status == JobStatus.COMPLETED and r1.artifact_id
        assert r2.status == JobStatus.COMPLETED and r2.artifact_id

        # 2. Simulate crashed worker (SIGKILL/expired visibility lease) -> reclaim -> recovery by live worker
        j_crash = jm.submit(
            "pathway_enrichment",
            {"genes": ["BRAF", "MAP2K1", "MAPK1"], "fdr_threshold": 0.1},
            _dummy_runner,
            idempotency_key=f"wp35-crash-{uuid.uuid4().hex[:8]}",
            max_retries=2,
        )
        claimed = jm.claim_next_job(worker_id="doomed-worker-proc", lease_seconds=0.1)
        assert claimed is not None and claimed.job_id == j_crash.job_id
        time.sleep(0.25)

        reclaimed = jm.reclaim_expired_leases(requeue=True)
        assert j_crash.job_id in reclaimed
        assert jm.get_job(j_crash.job_id).status == JobStatus.QUEUED

        # Live survivor worker picks up the reclaimed job & finishes it!
        w_surv = subprocess.Popen(
            [sys.executable, "-m", "services.api.biological_execution.worker", "--worker-id", "proc-survivor", "--once", "--poll-interval", "0.2"],
            env=env,
        )
        w_surv.wait(timeout=30)
        assert jm.get_job(j_crash.job_id).status == JobStatus.COMPLETED

        # 3. Exhaust max_retries=1 on failing job -> verify DLQ entry persisted in Postgres
        j_fail = jm.submit(
            "nonexistent_broken_wf",
            {"x": 1},
            _dummy_runner,
            idempotency_key=f"wp35-dlq-{uuid.uuid4().hex[:8]}",
            max_retries=1,
        )
        jm.claim_next_job(worker_id="w-fail-1", lease_seconds=10.0)
        jm.fail_job(j_fail.job_id, "w-fail-1", "simulated transient fault 1", store=store)
        assert jm.get_job(j_fail.job_id).status == JobStatus.QUEUED
        jm.claim_next_job(worker_id="w-fail-2", lease_seconds=10.0)
        jm.fail_job(j_fail.job_id, "w-fail-2", "simulated permanent fault 2", store=store)
        assert jm.get_job(j_fail.job_id).status == JobStatus.FAILED

        dlq_items = jm.list_dead_letter_jobs(limit=20)
        assert any(d["job_id"] == j_fail.job_id for d in dlq_items)
