"""BIEL Durable SQLite/PostgreSQL-Backed Job Manager with Redis queue/heartbeat option, idempotency, timeouts, cancellation, and recovery."""

import json
import os
import sqlite3
import threading
from concurrent.futures import Future, ThreadPoolExecutor
from typing import Any, Callable, Dict, List, Optional

from sqlalchemy import create_engine, text

from packages.biological_contracts import JobStatus, ScientificArtifact, ScientificJob
from packages.biological_contracts.contracts import utc_now_iso
from services.api.biological_execution.artifacts import artifact_store
from services.api.core.logging import logger


class JobManager:
    """Thread-pool worker manager backed by durable SQLite or PostgreSQL state surviving restarts."""

    def __init__(
        self,
        max_workers: int = 4,
        db_path: str = "data/artifacts/biel_jobs.db",
        database_url: Optional[str] = None,
    ):
        self.db_path = db_path
        resolved_url = (database_url or os.getenv("DATABASE_URL", "")).strip()
        self.database_url: Optional[str] = (
            resolved_url
            if resolved_url.startswith(("postgresql://", "postgres://"))
            else None
        )
        self._pg_engine = (
            create_engine(self.database_url, pool_pre_ping=True, future=True)
            if self.database_url
            else None
        )
        self._redis_sync = None
        if os.getenv("BIEL_ENABLE_REDIS_QUEUE", "false").lower() in (
            "1",
            "true",
            "yes",
        ):
            try:
                import redis

                redis_url = (
                    os.getenv("REDIS_URL")
                    or f"redis://{os.getenv('REDIS_HOST', 'localhost')}:{os.getenv('REDIS_PORT', '6379')}/0"
                )
                client = redis.Redis.from_url(
                    redis_url, decode_responses=True, socket_timeout=1.5
                )
                client.ping()
                self._redis_sync = client
            except Exception as e:
                logger.warning(
                    f"Redis queue adapter unavailable, using local worker pool: {e}"
                )

        self._lock = threading.Lock()
        self._executor = ThreadPoolExecutor(
            max_workers=max_workers, thread_name_prefix="biel-worker"
        )
        self._futures: Dict[str, Future] = {}
        self._cancel_events: Dict[str, threading.Event] = {}
        self._init_db()

    @property
    def backend_kind(self) -> str:
        if self._pg_engine is not None and self._redis_sync is not None:
            return "postgresql+redis"
        if self._pg_engine is not None:
            return "postgresql"
        if self._redis_sync is not None:
            return "sqlite+redis"
        return "sqlite"

    def _connect(self) -> sqlite3.Connection:
        os.makedirs(os.path.dirname(self.db_path), exist_ok=True)
        conn = sqlite3.connect(self.db_path, check_same_thread=False)
        conn.execute("PRAGMA journal_mode=WAL;")
        return conn

    def _init_db(self) -> None:
        now = utc_now_iso()
        if self._pg_engine is not None:
            with self._pg_engine.begin() as conn:
                conn.execute(text("""
                    CREATE TABLE IF NOT EXISTS biel_jobs (
                        job_id TEXT PRIMARY KEY,
                        workflow_name TEXT NOT NULL,
                        status TEXT NOT NULL,
                        progress DOUBLE PRECISION NOT NULL,
                        created_at TEXT NOT NULL,
                        updated_at TEXT NOT NULL,
                        payload_json TEXT NOT NULL,
                        artifact_id TEXT,
                        error TEXT,
                        idempotency_key TEXT UNIQUE,
                        attempts INTEGER NOT NULL DEFAULT 0,
                        max_retries INTEGER NOT NULL DEFAULT 2,
                        lease_expires_at TEXT,
                        dead_letter_reason TEXT
                    );
                """))
                conn.execute(text("""
                    CREATE TABLE IF NOT EXISTS biel_dead_letter_jobs (
                        dlq_id TEXT PRIMARY KEY,
                        job_id TEXT NOT NULL,
                        workflow_name TEXT NOT NULL,
                        attempts INTEGER NOT NULL,
                        error TEXT NOT NULL,
                        payload_json TEXT NOT NULL,
                        failed_at TEXT NOT NULL
                    );
                """))
                conn.execute(
                    text("""
                        UPDATE biel_jobs
                        SET status = :failed, error = COALESCE(error, 'Interrupted by process restart before completion.'), updated_at = :now
                        WHERE status IN (:queued, :running);
                    """),
                    {
                        "failed": JobStatus.FAILED.value,
                        "now": now,
                        "queued": JobStatus.QUEUED.value,
                        "running": JobStatus.RUNNING.value,
                    },
                )
            return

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
        if self._pg_engine is not None:
            with self._pg_engine.begin() as conn:
                conn.execute(
                    text("""
                        INSERT INTO biel_jobs (
                            job_id, workflow_name, status, progress, created_at, updated_at,
                            payload_json, artifact_id, error, idempotency_key
                        ) VALUES (:job_id, :wf, :st, :prog, :ca, :ua, :pj, :aid, :err, :ikey)
                        ON CONFLICT(job_id) DO UPDATE SET
                            status = EXCLUDED.status,
                            progress = EXCLUDED.progress,
                            updated_at = EXCLUDED.updated_at,
                            artifact_id = EXCLUDED.artifact_id,
                            error = EXCLUDED.error;
                    """),
                    {
                        "job_id": job.job_id,
                        "wf": job.workflow_name,
                        "st": job.status.value,
                        "prog": float(job.progress),
                        "ca": job.created_at,
                        "ua": job.updated_at,
                        "pj": json.dumps(job.payload),
                        "aid": job.artifact_id,
                        "err": job.error,
                        "ikey": idempotency_key,
                    },
                )
            return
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

    def _ensure_reliability_schema(self, conn) -> None:
        cols = {
            row[1] for row in conn.execute("PRAGMA table_info(biel_jobs);").fetchall()
        }
        for col_def in [
            ("attempts", "INTEGER NOT NULL DEFAULT 0"),
            ("max_retries", "INTEGER NOT NULL DEFAULT 2"),
            ("lease_expires_at", "TEXT"),
            ("dead_letter_reason", "TEXT"),
        ]:
            if col_def[0] not in cols:
                conn.execute(
                    f"ALTER TABLE biel_jobs ADD COLUMN {col_def[0]} {col_def[1]};"
                )
        conn.execute("""
            CREATE TABLE IF NOT EXISTS biel_dead_letter_jobs (
                dlq_id TEXT PRIMARY KEY,
                job_id TEXT NOT NULL,
                workflow_name TEXT NOT NULL,
                attempts INTEGER NOT NULL,
                error TEXT NOT NULL,
                payload_json TEXT NOT NULL,
                failed_at TEXT NOT NULL
            );
            """)

    def _record_dead_letter(
        self, job: ScientificJob, attempts: int, error_msg: str
    ) -> None:
        import uuid

        dlq_id = f"dlq-{uuid.uuid4().hex[:12]}"
        if self._pg_engine is not None:
            with self._pg_engine.begin() as conn:
                conn.execute(
                    text(
                        "UPDATE biel_jobs SET attempts = :att, dead_letter_reason = :err WHERE job_id = :jid;"
                    ),
                    {"att": int(attempts), "err": error_msg, "jid": job.job_id},
                )
                conn.execute(
                    text("""
                        INSERT INTO biel_dead_letter_jobs (dlq_id, job_id, workflow_name, attempts, error, payload_json, failed_at)
                        VALUES (:did, :jid, :wf, :att, :err, :pj, :fa);
                    """),
                    {
                        "did": dlq_id,
                        "jid": job.job_id,
                        "wf": job.workflow_name,
                        "att": int(attempts),
                        "err": error_msg,
                        "pj": json.dumps(job.payload),
                        "fa": utc_now_iso(),
                    },
                )
            return
        with self._lock:
            conn = self._connect()
            try:
                self._ensure_reliability_schema(conn)
                conn.execute(
                    """
                    UPDATE biel_jobs SET attempts = ?, dead_letter_reason = ? WHERE job_id = ?;
                    """,
                    (int(attempts), error_msg, job.job_id),
                )
                conn.execute(
                    """
                    INSERT INTO biel_dead_letter_jobs (dlq_id, job_id, workflow_name, attempts, error, payload_json, failed_at)
                    VALUES (?, ?, ?, ?, ?, ?, ?);
                    """,
                    (
                        dlq_id,
                        job.job_id,
                        job.workflow_name,
                        int(attempts),
                        error_msg,
                        json.dumps(job.payload),
                        utc_now_iso(),
                    ),
                )
                conn.commit()
            finally:
                conn.close()

    def _update_lease(
        self, job_id: str, attempts: int, lease_iso: Optional[str]
    ) -> None:
        if self._pg_engine is not None:
            with self._pg_engine.begin() as conn:
                conn.execute(
                    text(
                        "UPDATE biel_jobs SET attempts = :att, lease_expires_at = :lexp WHERE job_id = :jid;"
                    ),
                    {"att": int(attempts), "lexp": lease_iso, "jid": job_id},
                )
            if self._redis_sync is not None and lease_iso is not None:
                self._redis_sync.hset(
                    f"protea:biel:heartbeat:{job_id}",
                    mapping={"attempts": attempts, "lease_expires_at": lease_iso},
                )
            return
        with self._lock:
            conn = self._connect()
            try:
                self._ensure_reliability_schema(conn)
                conn.execute(
                    "UPDATE biel_jobs SET attempts = ?, lease_expires_at = ? WHERE job_id = ?;",
                    (int(attempts), lease_iso, job_id),
                )
                conn.commit()
            finally:
                conn.close()

    def submit(
        self,
        workflow_name: str,
        payload: Dict[str, Any],
        runner: Callable[[Dict[str, Any], Callable[[float], None]], ScientificArtifact],
        idempotency_key: Optional[str] = None,
        timeout_seconds: float = 120.0,
        max_retries: int = 2,
    ) -> ScientificJob:
        if idempotency_key:
            if self._pg_engine is not None:
                with self._pg_engine.connect() as conn:
                    existing = conn.execute(
                        text(
                            "SELECT job_id, workflow_name, status, progress, created_at, updated_at, payload_json, artifact_id, error FROM biel_jobs WHERE idempotency_key = :ikey;"
                        ),
                        {"ikey": idempotency_key},
                    ).fetchone()
                    if existing:
                        return self._row_to_job(existing)
            else:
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
        if self._redis_sync is not None:
            self._redis_sync.rpush(
                "protea:biel:queue",
                json.dumps({"job_id": job.job_id, "workflow_name": workflow_name}),
            )

        import datetime as _dt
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

            last_exc: Optional[Exception] = None
            attempts = 0
            while attempts <= max(0, int(max_retries)):
                attempts += 1
                lease_exp = (
                    _dt.datetime.now(_dt.timezone.utc)
                    + _dt.timedelta(seconds=float(timeout_seconds))
                ).isoformat()
                self._update_lease(job.job_id, attempts, lease_exp)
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
                        self._update_lease(job.job_id, attempts, None)
                    return
                except Exception as exc:
                    last_exc = exc
                    if cancel_ev.is_set() or isinstance(exc, TimeoutError):
                        break
                    if attempts <= int(max_retries):
                        _time.sleep(min(0.25, 0.05 * attempts))

            if not cancel_ev.is_set():
                err_msg = str(last_exc or "Unknown execution failure")
                job.status = JobStatus.FAILED
                job.error = err_msg
                job.updated_at = utc_now_iso()
                self._save_job(job)
                self._record_dead_letter(job, attempts, err_msg)

        self._futures[job.job_id] = self._executor.submit(_execute)
        return job

    def list_dead_letter_jobs(self, limit: int = 50) -> List[Dict[str, Any]]:
        if self._pg_engine is not None:
            with self._pg_engine.connect() as conn:
                rows = conn.execute(
                    text(
                        "SELECT dlq_id, job_id, workflow_name, attempts, error, payload_json, failed_at FROM biel_dead_letter_jobs ORDER BY failed_at DESC LIMIT :lim;"
                    ),
                    {"lim": int(limit)},
                ).fetchall()
                return [
                    {
                        "dlq_id": r[0],
                        "job_id": r[1],
                        "workflow_name": r[2],
                        "attempts": int(r[3]),
                        "error": r[4],
                        "payload": json.loads(r[5]),
                        "failed_at": r[6],
                    }
                    for r in rows
                ]
        with self._lock:
            conn = self._connect()
            try:
                self._ensure_reliability_schema(conn)
                cur = conn.execute(
                    "SELECT dlq_id, job_id, workflow_name, attempts, error, payload_json, failed_at FROM biel_dead_letter_jobs ORDER BY failed_at DESC LIMIT ?;",
                    (int(limit),),
                )
                return [
                    {
                        "dlq_id": r[0],
                        "job_id": r[1],
                        "workflow_name": r[2],
                        "attempts": int(r[3]),
                        "error": r[4],
                        "payload": json.loads(r[5]),
                        "failed_at": r[6],
                    }
                    for r in cur.fetchall()
                ]
            finally:
                conn.close()

    def reclaim_expired_leases(self) -> List[str]:
        now_iso = utc_now_iso()
        reclaimed: List[str] = []
        if self._pg_engine is not None:
            with self._pg_engine.begin() as conn:
                rows = conn.execute(
                    text(
                        "SELECT job_id FROM biel_jobs WHERE status = :st AND lease_expires_at IS NOT NULL AND lease_expires_at < :now;"
                    ),
                    {"st": JobStatus.RUNNING.value, "now": now_iso},
                ).fetchall()
                reclaimed = [r[0] for r in rows]
                if reclaimed:
                    conn.execute(
                        text(
                            "UPDATE biel_jobs SET status = :failed, error = :err, lease_expires_at = NULL, updated_at = :now WHERE status = :st AND lease_expires_at IS NOT NULL AND lease_expires_at < :now;"
                        ),
                        {
                            "failed": JobStatus.FAILED.value,
                            "err": "Worker visibility lease expired",
                            "now": now_iso,
                            "st": JobStatus.RUNNING.value,
                        },
                    )
            return reclaimed
        with self._lock:
            conn = self._connect()
            try:
                self._ensure_reliability_schema(conn)
                cur = conn.execute(
                    "SELECT job_id FROM biel_jobs WHERE status = ? AND lease_expires_at IS NOT NULL AND lease_expires_at < ?;",
                    (JobStatus.RUNNING.value, now_iso),
                )
                reclaimed = [r[0] for r in cur.fetchall()]
                if reclaimed:
                    conn.execute(
                        "UPDATE biel_jobs SET status = ?, error = ?, lease_expires_at = NULL, updated_at = ? WHERE status = ? AND lease_expires_at IS NOT NULL AND lease_expires_at < ?;",
                        (
                            JobStatus.FAILED.value,
                            "Worker visibility lease expired",
                            now_iso,
                            JobStatus.RUNNING.value,
                            now_iso,
                        ),
                    )
                    conn.commit()
            finally:
                conn.close()
        return reclaimed

    def get_job(self, job_id: str) -> Optional[ScientificJob]:
        if self._pg_engine is not None:
            with self._pg_engine.connect() as conn:
                row = conn.execute(
                    text(
                        "SELECT job_id, workflow_name, status, progress, created_at, updated_at, payload_json, artifact_id, error FROM biel_jobs WHERE job_id = :jid;"
                    ),
                    {"jid": job_id},
                ).fetchone()
                return self._row_to_job(row) if row else None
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
        if self._pg_engine is not None:
            with self._pg_engine.connect() as conn:
                rows = conn.execute(
                    text(
                        "SELECT job_id, workflow_name, status, progress, created_at, updated_at, payload_json, artifact_id, error FROM biel_jobs ORDER BY created_at DESC LIMIT :lim;"
                    ),
                    {"lim": int(limit)},
                ).fetchall()
                return [self._row_to_job(r) for r in rows]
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
