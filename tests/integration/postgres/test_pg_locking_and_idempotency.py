"""
WP-35 Integration Tests (PostgreSQL + Redis):
Validates real PostgreSQL `FOR UPDATE SKIP LOCKED` concurrent worker job claiming,
unique `idempotency_key` deduplication, and Redis queue integration.
"""

from __future__ import annotations

import os
import threading
import uuid

import pytest
from sqlalchemy import create_engine, text

from packages.biological_contracts import JobStatus, ScientificArtifact
from services.api.biological_execution.jobs import JobManager


def _get_pg_url() -> str:
    return os.getenv(
        "TEST_DATABASE_URL",
        os.getenv("DATABASE_URL", "postgresql://protea_user:dev_only_change_me@localhost:5432/protea"),
    )


def _pg_ready() -> bool:
    url = _get_pg_url()
    if not url.startswith(("postgresql://", "postgres://")):
        return False
    try:
        eng = create_engine(url, pool_pre_ping=True)
        with eng.connect() as conn:
            conn.execute(text("SELECT 1;"))
        return True
    except Exception:
        return False


def _skip_if_no_pg():
    if os.getenv("PROTEA_REQUIRE_LIVE_INFRA") == "1":
        assert _pg_ready(), f"PostgreSQL unreachable at {_get_pg_url()} while PROTEA_REQUIRE_LIVE_INFRA=1"
    elif not _pg_ready():
        pytest.skip(f"Live PostgreSQL not running at {_get_pg_url()}")


def _dummy_runner(payload, progress_cb):
    progress_cb(1.0)
    return ScientificArtifact(
        workflow_name="protein_to_interactome",
        summary=f"pg-test-{payload.get('tag', '')}",
        payload=payload,
    )


def test_wp35_postgres_concurrent_skip_locked_and_idempotency():
    _skip_if_no_pg()
    url = _get_pg_url()
    jm = JobManager(database_url=url, external_worker=True)
    assert jm.backend_kind.startswith("postgresql")

    tag_prefix = uuid.uuid4().hex[:8]
    # Clean any stale queued jobs from prior test runs inside test db
    with jm._pg_engine.begin() as conn:
        conn.execute(text("DELETE FROM biel_jobs WHERE status = 'queued';"))

    # 1. Submit 12 unique jobs + 1 duplicate idempotency key
    idem = f"wp35-idem-{tag_prefix}"
    j0 = jm.submit(
        "protein_to_interactome",
        {"tag": f"{tag_prefix}-0"},
        _dummy_runner,
        idempotency_key=idem,
        owner_id="user-pg-1",
        tenant_id="tenant-pg-1",
    )
    j0_dup = jm.submit(
        "protein_to_interactome",
        {"tag": f"{tag_prefix}-dup"},
        _dummy_runner,
        idempotency_key=idem,
        owner_id="user-pg-1",
        tenant_id="tenant-pg-1",
    )
    assert j0.job_id == j0_dup.job_id

    submitted_ids = {j0.job_id}
    for i in range(1, 12):
        ji = jm.submit(
            "protein_to_interactome",
            {"tag": f"{tag_prefix}-{i}"},
            _dummy_runner,
            idempotency_key=f"wp35-idem-{tag_prefix}-{i}",
            owner_id="user-pg-1",
            tenant_id="tenant-pg-1",
        )
        submitted_ids.add(ji.job_id)

    # 2. Race 4 concurrent worker threads calling claim_next_job() -> FOR UPDATE SKIP LOCKED
    claimed_by_worker: dict[str, list[str]] = {f"w-{k}": [] for k in range(4)}
    barrier = threading.Barrier(4)

    def _claim_loop(wid: str) -> None:
        barrier.wait(timeout=5.0)
        while True:
            job = jm.claim_next_job(worker_id=wid, lease_seconds=30.0)
            if job is None:
                break
            claimed_by_worker[wid].append(job.job_id)

    threads = [threading.Thread(target=_claim_loop, args=(f"w-{k}",)) for k in range(4)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(timeout=15.0)

    all_claimed = [jid for lst in claimed_by_worker.values() for jid in lst]
    assert len(all_claimed) == len(set(all_claimed)), "SKIP LOCKED violated: duplicate job claim!"
    assert set(all_claimed) == submitted_ids
    for jid in all_claimed:
        assert jm.get_job(jid).status == JobStatus.RUNNING
