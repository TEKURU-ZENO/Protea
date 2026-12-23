"""
PROTEA BIEL Distributed External Worker Process (WP-29).

Runs out-of-process from the FastAPI web server (`python -m services.api.biological_execution.worker`):
  - Claims QUEUED jobs atomically via SQLite/PostgreSQL visibility leases (+ optional Redis queue)
  - Sends periodic heartbeats extending the lease while workflows execute
  - Enforces policy_gate validation before persisting content-addressed ScientificArtifacts
  - Requeues expired visibility leases from crashed workers and honors SIGTERM/SIGINT cleanly
"""

from __future__ import annotations

import argparse
import os
import signal
import socket
import sys
import threading
import time
from typing import Optional

from services.api.biological_execution.artifacts import ArtifactStore, artifact_store
from services.api.biological_execution.jobs import JobManager
from services.api.biological_execution.policies import policy_gate
from services.api.biological_execution.workflows import WORKFLOW_REGISTRY
from services.api.core.logging import logger


def execute_single_job(
    jm: JobManager,
    store: ArtifactStore,
    worker_id: str,
    lease_seconds: float = 60.0,
) -> Optional[str]:
    """Attempts to claim and execute one QUEUED job. Returns job_id if processed, else None."""
    job = jm.claim_next_job(worker_id=worker_id, lease_seconds=lease_seconds)
    if job is None:
        return None

    logger.info(
        f"[BIEL-WORKER {worker_id}] Claimed job {job.job_id} workflow={job.workflow_name} owner={job.owner_id}"
    )
    if job.workflow_name not in WORKFLOW_REGISTRY:
        jm.fail_job(
            job.job_id,
            worker_id,
            f"Workflow '{job.workflow_name}' not registered on worker.",
            store=store,
        )
        return job.job_id

    runner = WORKFLOW_REGISTRY[job.workflow_name]["runner"]
    stop_hb = threading.Event()

    def _heartbeat_loop() -> None:
        interval = max(1.0, float(lease_seconds) / 3.0)
        while not stop_hb.wait(interval):
            try:
                jm.heartbeat_job(job.job_id, worker_id, lease_seconds=lease_seconds)
            except Exception as exc:
                logger.warning(
                    f"[BIEL-WORKER {worker_id}] Heartbeat error for {job.job_id}: {exc}"
                )

    hb_thread = threading.Thread(target=_heartbeat_loop, daemon=True)
    hb_thread.start()

    def _progress_cb(pct: float) -> None:
        if stop_hb.is_set():
            return
        jm.heartbeat_job(
            job.job_id, worker_id, lease_seconds=lease_seconds, progress=float(pct)
        )

    try:
        artifact = runner(job.payload, _progress_cb)
        artifact.owner_id = job.owner_id
        artifact.tenant_id = job.tenant_id
        policy_gate.validate_artifact(artifact)
        saved = jm.complete_job(job.job_id, worker_id, artifact, store=store)
        if saved:
            logger.info(
                f"[BIEL-WORKER {worker_id}] Completed job {job.job_id} -> {saved.artifact_id}"
            )
    except Exception as exc:
        logger.warning(
            f"[BIEL-WORKER {worker_id}] Job {job.job_id} execution failed: {exc}"
        )
        jm.fail_job(job.job_id, worker_id, str(exc), store=store)
    finally:
        stop_hb.set()
        hb_thread.join(timeout=1.5)

    return job.job_id


def run_worker_loop(
    worker_id: Optional[str] = None,
    db_path: str = "data/artifacts/biel_jobs.db",
    artifacts_dir: str = "data/artifacts/runs",
    database_url: Optional[str] = None,
    lease_seconds: float = 60.0,
    poll_interval: float = 1.0,
    once: bool = False,
    max_jobs: Optional[int] = None,
) -> int:
    """Runs distributed BIEL worker loop until shutdown signal or --once exhaustion. Returns jobs processed."""
    wid = worker_id or f"{socket.gethostname()}-{os.getpid()}"
    jm = JobManager(db_path=db_path, database_url=database_url, external_worker=True)
    store = (
        ArtifactStore(base_dir=artifacts_dir)
        if artifacts_dir != artifact_store.base_dir
        else artifact_store
    )
    shutdown_flag = threading.Event()

    def _handle_sig(_signum, _frame):
        shutdown_flag.set()

    for sig in (signal.SIGINT, signal.SIGTERM):
        try:
            signal.signal(sig, _handle_sig)
        except (ValueError, OSError, RuntimeError) as exc:
            logger.debug(f"Signal handler registration skipped for {sig}: {exc}")

    processed = 0
    last_reclaim = 0.0
    while not shutdown_flag.is_set():
        now = time.monotonic()
        if (now - last_reclaim) >= max(2.0, lease_seconds / 2.0):
            try:
                reclaimed = jm.reclaim_expired_leases(requeue=True)
                if reclaimed:
                    logger.info(
                        f"[BIEL-WORKER {wid}] Reclaimed & requeued expired jobs: {reclaimed}"
                    )
            except Exception as exc:
                logger.warning(f"[BIEL-WORKER {wid}] Lease reclaim error: {exc}")
            last_reclaim = now

        jid = execute_single_job(jm, store, worker_id=wid, lease_seconds=lease_seconds)
        if jid is not None:
            processed += 1
            if max_jobs is not None and processed >= max_jobs:
                break
            continue

        if once:
            break
        shutdown_flag.wait(timeout=poll_interval)

    return processed


def main(argv: Optional[list] = None) -> None:
    parser = argparse.ArgumentParser(
        description="PROTEA BIEL Distributed External Worker"
    )
    parser.add_argument("--worker-id", default=None)
    parser.add_argument(
        "--db-path", default=os.getenv("BIEL_JOBS_DB", "data/artifacts/biel_jobs.db")
    )
    parser.add_argument(
        "--artifacts-dir",
        default=os.getenv("BIEL_ARTIFACTS_DIR", "data/artifacts/runs"),
    )
    parser.add_argument("--database-url", default=os.getenv("DATABASE_URL"))
    parser.add_argument("--lease-seconds", type=float, default=60.0)
    parser.add_argument("--poll-interval", type=float, default=1.0)
    parser.add_argument(
        "--once", action="store_true", help="Drain queued jobs and exit."
    )
    parser.add_argument("--max-jobs", type=int, default=None)
    args = parser.parse_args(argv)

    n = run_worker_loop(
        worker_id=args.worker_id,
        db_path=args.db_path,
        artifacts_dir=args.artifacts_dir,
        database_url=args.database_url,
        lease_seconds=args.lease_seconds,
        poll_interval=args.poll_interval,
        once=args.once,
        max_jobs=args.max_jobs,
    )
    print(f"BIEL worker finished cleanly (processed={n})", flush=True)


if __name__ == "__main__":
    main(sys.argv[1:])
