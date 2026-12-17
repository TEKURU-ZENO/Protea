"""BIEL Durable SQLite-Backed Job Manager with idempotency, timeouts, cancellation, and recovery."""

import json
import os
import sqlite3
import threading
from concurrent.futures import Future, ThreadPoolExecutor
from typing import Any, Callable, Dict, List, Optional

from packages.biological_contracts import JobStatus, ScientificArtifact, ScientificJob
from packages.biological_contracts.contracts import utc_now_iso
from services.api.biological_execution.artifacts import artifact_store


class JobManager:
    """Thread-pool worker manager backed by durable SQLite state surviving restarts."""

    def __init__(
        self, max_workers: int = 4, db_path: str = "data/artifacts/biel_jobs.db"
    ):
        self.db_path = db_path
        self._lock = threading.Lock()
        self._executor = ThreadPoolExecutor(
            max_workers=max_workers, thread_name_prefix="biel-worker"
        )
        self._futures: Dict[str, Future] = {}
        self._cancel_events: Dict[str, threading.Event] = {}
        self._init_db()

    def _connect(self) -> sqlite3.Connection:
        os.makedirs(os.path.dirname(self.db_path), exist_ok=True)
        conn = sqlite3.connect(self.db_path, check_same_thread=False)
        conn.execute("PRAGMA journal_mode=WAL;")
        return conn

    def _init_db(self) -> None:
        with self._lock:
            conn = self._connect()
            try:
                conn.execute("""
                    CREATE TABLE IF NOT EXISTS biel_jobs (
                        job_id TEXT PRIMARY KEY,
                        workflow_name TEXT NOT NULL,
                        status TEXT NOT NULL,
                        progress REAL NOT NULL,
                        created_at TEXT NOT NULL,
                        updated_at TEXT NOT NULL,
                        payload_json TEXT NOT NULL,
                        artifact_id TEXT,
                        error TEXT,
                        idempotency_key TEXT UNIQUE
                    );
                    """)
                # Crash recovery: jobs left running/queued before process restart cannot silently resume
                now = utc_now_iso()
                conn.execute(
                    """
                    UPDATE biel_jobs
                    SET status = ?, error = COALESCE(error, 'Interrupted by process restart before completion.'), updated_at = ?
                    WHERE status IN (?, ?);
                    """,
                    (
                        JobStatus.FAILED.value,
                        now,
                        JobStatus.QUEUED.value,
                        JobStatus.RUNNING.value,
                    ),
                )
                conn.commit()
            finally:
                conn.close()

    def _save_job(
        self, job: ScientificJob, idempotency_key: Optional[str] = None
    ) -> None:
        with self._lock:
            conn = self._connect()
            try:
                conn.execute(
                    """
                    INSERT INTO biel_jobs (
                        job_id, workflow_name, status, progress, created_at, updated_at,
                        payload_json, artifact_id, error, idempotency_key
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    ON CONFLICT(job_id) DO UPDATE SET
                        status = excluded.status,
                        progress = excluded.progress,
                        updated_at = excluded.updated_at,
                        artifact_id = excluded.artifact_id,
                        error = excluded.error;
                    """,
                    (
                        job.job_id,
                        job.workflow_name,
                        job.status.value,
                        float(job.progress),
                        job.created_at,
                        job.updated_at,
                        json.dumps(job.payload),
                        job.artifact_id,
                        job.error,
                        idempotency_key,
                    ),
                )
                conn.commit()
            finally:
                conn.close()

    @staticmethod
    def _row_to_job(row: tuple) -> ScientificJob:
        return ScientificJob(
            job_id=row[0],
            workflow_name=row[1],
            status=JobStatus(row[2]),
            progress=float(row[3]),
            created_at=row[4],
            updated_at=row[5],
            payload=json.loads(row[6]),
            artifact_id=row[7],
            error=row[8],
        )

    def submit(
        self,
        workflow_name: str,
        payload: Dict[str, Any],
        runner: Callable[[Dict[str, Any], Callable[[float], None]], ScientificArtifact],
        idempotency_key: Optional[str] = None,
        timeout_seconds: float = 120.0,
    ) -> ScientificJob:
        if idempotency_key:
            with self._lock:
                conn = self._connect()
                try:
                    cur = conn.execute(
                        "SELECT job_id, workflow_name, status, progress, created_at, updated_at, payload_json, artifact_id, error FROM biel_jobs WHERE idempotency_key = ?;",
                        (idempotency_key,),
                    )
                    existing = cur.fetchone()
                    if existing:
                        return self._row_to_job(existing)
                finally:
                    conn.close()

        job = ScientificJob(
            workflow_name=workflow_name,
            status=JobStatus.QUEUED,
            progress=0.0,
            payload=payload,
        )
        cancel_ev = threading.Event()
        self._cancel_events[job.job_id] = cancel_ev
        self._save_job(job, idempotency_key=idempotency_key)

        import time as _time

        started_wall = _time.monotonic()

        def _update_progress(pct: float) -> None:
            if cancel_ev.is_set():
                raise RuntimeError("Job cancelled by user")
            if (_time.monotonic() - started_wall) > timeout_seconds:
                raise TimeoutError(
                    f"Workflow exceeded timeout limit ({timeout_seconds}s)."
                )
            job.progress = max(0.0, min(1.0, pct))
            job.updated_at = utc_now_iso()
            self._save_job(job)

        def _execute() -> None:
            if cancel_ev.is_set():
                return
            job.status = JobStatus.RUNNING
            job.progress = 0.1
            job.updated_at = utc_now_iso()
            self._save_job(job)
            try:
                artifact = runner(payload, _update_progress)
                artifact.job_id = job.job_id
                saved_art = artifact_store.save(artifact)
                if not cancel_ev.is_set():
                    job.status = JobStatus.COMPLETED
                    job.progress = 1.0
                    job.artifact_id = saved_art.artifact_id
                    job.updated_at = utc_now_iso()
                    self._save_job(job)
            except Exception as exc:
                if not cancel_ev.is_set():
                    job.status = JobStatus.FAILED
                    job.error = str(exc)
                    job.updated_at = utc_now_iso()
                    self._save_job(job)

        self._futures[job.job_id] = self._executor.submit(_execute)
        return job

    def get_job(self, job_id: str) -> Optional[ScientificJob]:
        with self._lock:
            conn = self._connect()
            try:
                cur = conn.execute(
                    "SELECT job_id, workflow_name, status, progress, created_at, updated_at, payload_json, artifact_id, error FROM biel_jobs WHERE job_id = ?;",
                    (job_id,),
                )
                row = cur.fetchone()
                return self._row_to_job(row) if row else None
            finally:
                conn.close()

    def list_jobs(self, limit: int = 50) -> List[ScientificJob]:
        with self._lock:
            conn = self._connect()
            try:
                cur = conn.execute(
                    "SELECT job_id, workflow_name, status, progress, created_at, updated_at, payload_json, artifact_id, error FROM biel_jobs ORDER BY created_at DESC LIMIT ?;",
                    (int(limit),),
                )
                return [self._row_to_job(r) for r in cur.fetchall()]
            finally:
                conn.close()

    def cancel_job(self, job_id: str) -> Optional[ScientificJob]:
        job = self.get_job(job_id)
        if not job:
            return None
        if job.status in (JobStatus.QUEUED, JobStatus.RUNNING):
            ev = self._cancel_events.get(job_id)
            if ev:
                ev.set()
            fut = self._futures.get(job_id)
            if fut:
                fut.cancel()
            job.status = JobStatus.CANCELLED
            job.updated_at = utc_now_iso()
            self._save_job(job)
        return job


job_manager = JobManager()
