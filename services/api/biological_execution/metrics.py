"""
WP-35: Prometheus Telemetry for BIEL Distributed Jobs, Leases & Artifact Storage.
"""

from __future__ import annotations

from prometheus_client import Counter, Gauge, Histogram
from sqlalchemy import text

from packages.biological_contracts import JobStatus
from services.api.core.logging import logger

BIEL_QUEUE_DEPTH = Gauge(
    "biel_jobs_queued_total",
    "Current number of QUEUED BIEL jobs awaiting claim",
)
BIEL_RUNNING_JOBS = Gauge(
    "biel_jobs_running_total",
    "Current number of RUNNING BIEL jobs held by workers",
)
BIEL_DLQ_DEPTH = Gauge(
    "biel_dlq_jobs_total",
    "Current number of jobs in the BIEL dead-letter queue",
)
BIEL_JOBS_SUBMITTED = Counter(
    "biel_jobs_submitted_total",
    "Total BIEL jobs submitted",
    ["workflow_name"],
)
BIEL_JOBS_COMPLETED = Counter(
    "biel_jobs_completed_total",
    "Total BIEL jobs completed successfully",
    ["workflow_name"],
)
BIEL_JOBS_FAILED = Counter(
    "biel_jobs_failed_total",
    "Total BIEL jobs that exhausted retries or failed terminally",
    ["workflow_name"],
)
BIEL_JOB_RETRIES = Counter(
    "biel_job_retries_total",
    "Total BIEL job retry requeues",
    ["workflow_name"],
)
BIEL_LEASE_EXPIRATIONS = Counter(
    "biel_lease_expirations_total",
    "Total expired worker visibility leases reclaimed",
)
BIEL_HEARTBEATS = Counter(
    "biel_worker_heartbeats_total",
    "Total worker lease heartbeat renewals",
)
BIEL_JOB_WAIT_SECONDS = Histogram(
    "biel_job_queue_wait_seconds",
    "Elapsed seconds between job creation and worker claim",
    ["workflow_name"],
    buckets=(0.05, 0.25, 1.0, 2.5, 5.0, 15.0, 60.0, 300.0),
)
BIEL_JOB_EXECUTION_SECONDS = Histogram(
    "biel_job_execution_duration_seconds",
    "Elapsed seconds from job claim/start to completion or failure",
    ["workflow_name"],
    buckets=(0.05, 0.25, 1.0, 2.5, 5.0, 15.0, 60.0, 300.0),
)
BIEL_ARTIFACT_WRITES = Counter(
    "biel_artifact_writes_total",
    "Artifact persistence attempts by storage backend and outcome",
    ["backend", "status"],
)
BIEL_ARTIFACT_BYTES = Counter(
    "biel_artifact_bytes_total",
    "Total serialized artifact bytes persisted",
    ["backend"],
)


def refresh_biel_gauges(job_manager) -> dict:
    """Queries durable job storage and refreshes queue depth, running count, and DLQ depth gauges."""
    queued = 0
    running = 0
    dlq = 0
    try:
        if getattr(job_manager, "_pg_engine", None) is not None:
            with job_manager._pg_engine.connect() as conn:
                rows = conn.execute(
                    text("SELECT status, COUNT(*) FROM biel_jobs GROUP BY status;")
                ).fetchall()
                counts = {str(r[0]): int(r[1]) for r in rows}
                queued = counts.get(JobStatus.QUEUED.value, 0)
                running = counts.get(JobStatus.RUNNING.value, 0)
                dlq_row = conn.execute(
                    text("SELECT COUNT(*) FROM biel_dead_letter_jobs;")
                ).fetchone()
                dlq = int(dlq_row[0]) if dlq_row else 0
        else:
            conn = job_manager._connect()
            try:
                job_manager._ensure_reliability_schema(conn)
                rows = conn.execute(
                    "SELECT status, COUNT(*) FROM biel_jobs GROUP BY status;"
                ).fetchall()
                counts = {str(r[0]): int(r[1]) for r in rows}
                queued = counts.get(JobStatus.QUEUED.value, 0)
                running = counts.get(JobStatus.RUNNING.value, 0)
                dlq_row = conn.execute(
                    "SELECT COUNT(*) FROM biel_dead_letter_jobs;"
                ).fetchone()
                dlq = int(dlq_row[0]) if dlq_row else 0
            finally:
                conn.close()
    except Exception as exc:
        logger.debug(f"BIEL Prometheus gauge refresh skipped: {exc}")

    BIEL_QUEUE_DEPTH.set(queued)
    BIEL_RUNNING_JOBS.set(running)
    BIEL_DLQ_DEPTH.set(dlq)
    return {"queued": queued, "running": running, "dlq": dlq}
