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
from services.api.biological_execution.metrics import (
    BIEL_HEARTBEATS,
    BIEL_JOB_EXECUTION_SECONDS,
    BIEL_JOB_RETRIES,
    BIEL_JOB_WAIT_SECONDS,
    BIEL_JOBS_COMPLETED,
    BIEL_JOBS_FAILED,
    BIEL_JOBS_SUBMITTED,
    BIEL_LEASE_EXPIRATIONS,
)
from services.api.core.logging import logger


class JobManager:
    """Thread-pool or external distributed worker manager backed by durable SQLite/PostgreSQL state."""

    def __init__(
        self,
        max_workers: int = 4,
        db_path: Optional[str] = None,
        database_url: Optional[str] = None,
        external_worker: Optional[bool] = None,
    ):
        self.db_path = db_path or os.getenv(
            "BIEL_JOBS_DB", "data/artifacts/biel_jobs.db"
        )
        self.external_worker_mode: bool = (
            bool(external_worker)
            if external_worker is not None
            else os.getenv("BIEL_EXTERNAL_WORKER", "false").lower()
            in ("1", "true", "yes")
        )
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
                        dead_letter_reason TEXT,
                        owner_id TEXT,
                        tenant_id TEXT,
                        worker_id TEXT
                    );
                """))
                conn.execute(
                    text(
                        "ALTER TABLE biel_jobs ADD COLUMN IF NOT EXISTS owner_id TEXT;"
                    )
                )
                conn.execute(
                    text(
                        "ALTER TABLE biel_jobs ADD COLUMN IF NOT EXISTS tenant_id TEXT;"
                    )
                )
                conn.execute(
                    text(
                        "ALTER TABLE biel_jobs ADD COLUMN IF NOT EXISTS worker_id TEXT;"
                    )
                )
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
                if not self.external_worker_mode:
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
                self._ensure_reliability_schema(conn)
                if not self.external_worker_mode:
                    # Single-process ThreadPool mode cannot resume local-memory Futures after restart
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
        self,
        job: ScientificJob,
        idempotency_key: Optional[str] = None,
        max_retries: Optional[int] = None,
    ) -> None:
        resolved_max_retries = 2 if max_retries is None else max(0, int(max_retries))
        if self._pg_engine is not None:
            with self._pg_engine.begin() as conn:
                conn.execute(
                    text("""
                        INSERT INTO biel_jobs (
                            job_id, workflow_name, status, progress, created_at, updated_at,
                            payload_json, artifact_id, error, idempotency_key, max_retries, owner_id, tenant_id, worker_id
                        ) VALUES (:job_id, :wf, :st, :prog, :ca, :ua, :pj, :aid, :err, :ikey, :mr, :oid, :tid, :wid)
                        ON CONFLICT(job_id) DO UPDATE SET
                            status = EXCLUDED.status,
                            progress = EXCLUDED.progress,
                            updated_at = EXCLUDED.updated_at,
                            artifact_id = EXCLUDED.artifact_id,
                            error = EXCLUDED.error,
                            worker_id = COALESCE(EXCLUDED.worker_id, biel_jobs.worker_id);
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
                        "mr": resolved_max_retries,
                        "oid": job.owner_id,
                        "tid": job.tenant_id,
                        "wid": job.worker_id,
                    },
                )
            return
        with self._lock:
            conn = self._connect()
            try:
                self._ensure_reliability_schema(conn)
                conn.execute(
                    """
                    INSERT INTO biel_jobs (
                        job_id, workflow_name, status, progress, created_at, updated_at,
                        payload_json, artifact_id, error, idempotency_key, max_retries, owner_id, tenant_id, worker_id
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    ON CONFLICT(job_id) DO UPDATE SET
                        status = excluded.status,
                        progress = excluded.progress,
                        updated_at = excluded.updated_at,
                        artifact_id = excluded.artifact_id,
                        error = excluded.error,
                        worker_id = COALESCE(excluded.worker_id, biel_jobs.worker_id);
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
                        resolved_max_retries,
                        job.owner_id,
                        job.tenant_id,
                        job.worker_id,
                    ),
                )
                conn.commit()
            finally:
                conn.close()

    @staticmethod
    def _observe_queue_wait(job: ScientificJob) -> None:
        try:
            import datetime as _dt

            c_at = _dt.datetime.fromisoformat(job.created_at.replace("Z", "+00:00"))
            delta = max(
                0.0, (_dt.datetime.now(_dt.timezone.utc) - c_at).total_seconds()
            )
            BIEL_JOB_WAIT_SECONDS.labels(workflow_name=job.workflow_name).observe(delta)
        except Exception as exc:
            logger.debug(f"BIEL queue wait histogram skipped: {exc}")

    @staticmethod
    def _record_heartbeat_result(ok: bool) -> bool:
        if ok:
            BIEL_HEARTBEATS.inc()
        return ok

    @staticmethod
    def _observe_completion(job: ScientificJob) -> None:
        BIEL_JOBS_COMPLETED.labels(workflow_name=job.workflow_name).inc()
        try:
            import datetime as _dt

            c_at = _dt.datetime.fromisoformat(job.created_at.replace("Z", "+00:00"))
            delta = max(
                0.0, (_dt.datetime.now(_dt.timezone.utc) - c_at).total_seconds()
            )
            BIEL_JOB_EXECUTION_SECONDS.labels(workflow_name=job.workflow_name).observe(
                delta
            )
        except Exception as exc:
            logger.debug(f"BIEL queue wait histogram skipped: {exc}")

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
            owner_id=row[9] if len(row) > 9 else None,
            tenant_id=row[10] if len(row) > 10 else None,
            worker_id=row[11] if len(row) > 11 else None,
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
            ("owner_id", "TEXT"),
            ("tenant_id", "TEXT"),
            ("worker_id", "TEXT"),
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
        owner_id: Optional[str] = None,
        tenant_id: Optional[str] = None,
    ) -> ScientificJob:
        if idempotency_key:
            if self._pg_engine is not None:
                with self._pg_engine.connect() as conn:
                    existing = conn.execute(
                        text(
                            "SELECT job_id, workflow_name, status, progress, created_at, updated_at, payload_json, artifact_id, error, owner_id, tenant_id, worker_id FROM biel_jobs WHERE idempotency_key = :ikey;"
                        ),
                        {"ikey": idempotency_key},
                    ).fetchone()
                    if existing:
                        return self._row_to_job(existing)
            else:
                with self._lock:
                    conn = self._connect()
                    try:
                        self._ensure_reliability_schema(conn)
                        cur = conn.execute(
                            "SELECT job_id, workflow_name, status, progress, created_at, updated_at, payload_json, artifact_id, error, owner_id, tenant_id, worker_id FROM biel_jobs WHERE idempotency_key = ?;",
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
            owner_id=owner_id,
            tenant_id=tenant_id,
        )
        cancel_ev = threading.Event()
        self._cancel_events[job.job_id] = cancel_ev
        self._save_job(job, idempotency_key=idempotency_key, max_retries=max_retries)
        BIEL_JOBS_SUBMITTED.labels(workflow_name=workflow_name).inc()
        if self._redis_sync is not None:
            self._redis_sync.rpush(
                "protea:biel:queue",
                json.dumps({"job_id": job.job_id, "workflow_name": workflow_name}),
            )

        if self.external_worker_mode:
            return job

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
                    artifact.owner_id = job.owner_id
                    artifact.tenant_id = job.tenant_id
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

    def _push_redis_job(self, job_id: str, workflow_name: str) -> None:
        if self._redis_sync is not None:
            try:
                self._redis_sync.rpush(
                    "protea:biel:queue",
                    json.dumps({"job_id": job_id, "workflow_name": workflow_name}),
                )
            except Exception as e:
                logger.warning(f"Failed pushing job {job_id} to Redis queue: {e}")

    def claim_next_job(
        self, worker_id: str, lease_seconds: float = 60.0
    ) -> Optional[ScientificJob]:
        """
        Atomically claims the next QUEUED job for execution by an external distributed worker.
        Guarantees idempotent mutual exclusion across concurrent worker processes.
        """
        import datetime as _dt

        now_iso = utc_now_iso()
        lease_iso = (
            _dt.datetime.now(_dt.timezone.utc)
            + _dt.timedelta(seconds=float(lease_seconds))
        ).isoformat()

        candidate_id: Optional[str] = None
        if self._redis_sync is not None:
            try:
                raw_msg = self._redis_sync.lpop("protea:biel:queue")
                if raw_msg:
                    candidate_id = json.loads(raw_msg).get("job_id")
            except Exception:
                candidate_id = None

        if self._pg_engine is not None:
            with self._pg_engine.begin() as conn:
                if candidate_id:
                    res = conn.execute(
                        text(
                            "UPDATE biel_jobs SET status = :run, worker_id = :wid, attempts = attempts + 1, "
                            "lease_expires_at = :lexp, progress = 0.1, updated_at = :now "
                            "WHERE job_id = :jid AND status = :q;"
                        ),
                        {
                            "run": JobStatus.RUNNING.value,
                            "wid": worker_id,
                            "lexp": lease_iso,
                            "now": now_iso,
                            "jid": candidate_id,
                            "q": JobStatus.QUEUED.value,
                        },
                    )
                    if res.rowcount != 1:
                        candidate_id = None
                if not candidate_id:
                    row = conn.execute(
                        text(
                            "SELECT job_id FROM biel_jobs WHERE status = :q ORDER BY created_at ASC LIMIT 1 FOR UPDATE SKIP LOCKED;"
                        ),
                        {"q": JobStatus.QUEUED.value},
                    ).fetchone()
                    if not row:
                        return None
                    candidate_id = row[0]
                    res = conn.execute(
                        text(
                            "UPDATE biel_jobs SET status = :run, worker_id = :wid, attempts = attempts + 1, "
                            "lease_expires_at = :lexp, progress = 0.1, updated_at = :now "
                            "WHERE job_id = :jid AND status = :q;"
                        ),
                        {
                            "run": JobStatus.RUNNING.value,
                            "wid": worker_id,
                            "lexp": lease_iso,
                            "now": now_iso,
                            "jid": candidate_id,
                            "q": JobStatus.QUEUED.value,
                        },
                    )
                    if res.rowcount != 1:
                        return None
                row_out = conn.execute(
                    text(
                        "SELECT job_id, workflow_name, status, progress, created_at, updated_at, "
                        "payload_json, artifact_id, error, owner_id, tenant_id, worker_id "
                        "FROM biel_jobs WHERE job_id = :jid;"
                    ),
                    {"jid": candidate_id},
                ).fetchone()
                claimed_job = self._row_to_job(row_out) if row_out else None
                if claimed_job:
                    self._observe_queue_wait(claimed_job)
                return claimed_job

        with self._lock:
            conn = self._connect()
            try:
                self._ensure_reliability_schema(conn)
                conn.execute("BEGIN IMMEDIATE;")
                if candidate_id:
                    cur = conn.execute(
                        "UPDATE biel_jobs SET status = ?, worker_id = ?, attempts = COALESCE(attempts, 0) + 1, "
                        "lease_expires_at = ?, progress = 0.1, updated_at = ? WHERE job_id = ? AND status = ?;",
                        (
                            JobStatus.RUNNING.value,
                            worker_id,
                            lease_iso,
                            now_iso,
                            candidate_id,
                            JobStatus.QUEUED.value,
                        ),
                    )
                    if cur.rowcount != 1:
                        candidate_id = None
                if not candidate_id:
                    row = conn.execute(
                        "SELECT job_id FROM biel_jobs WHERE status = ? ORDER BY created_at ASC LIMIT 1;",
                        (JobStatus.QUEUED.value,),
                    ).fetchone()
                    if not row:
                        conn.commit()
                        return None
                    candidate_id = row[0]
                    cur = conn.execute(
                        "UPDATE biel_jobs SET status = ?, worker_id = ?, attempts = COALESCE(attempts, 0) + 1, "
                        "lease_expires_at = ?, progress = 0.1, updated_at = ? WHERE job_id = ? AND status = ?;",
                        (
                            JobStatus.RUNNING.value,
                            worker_id,
                            lease_iso,
                            now_iso,
                            candidate_id,
                            JobStatus.QUEUED.value,
                        ),
                    )
                    if cur.rowcount != 1:
                        conn.commit()
                        return None
                row_out = conn.execute(
                    "SELECT job_id, workflow_name, status, progress, created_at, updated_at, "
                    "payload_json, artifact_id, error, owner_id, tenant_id, worker_id "
                    "FROM biel_jobs WHERE job_id = ?;",
                    (candidate_id,),
                ).fetchone()
                conn.commit()
                claimed_job = self._row_to_job(row_out) if row_out else None
                if claimed_job:
                    self._observe_queue_wait(claimed_job)
                return claimed_job
            finally:
                conn.close()

    def heartbeat_job(
        self,
        job_id: str,
        worker_id: str,
        lease_seconds: float = 60.0,
        progress: Optional[float] = None,
    ) -> bool:
        """Extends worker lease and optionally updates progress if worker still owns running job."""
        import datetime as _dt

        now_iso = utc_now_iso()
        lease_iso = (
            _dt.datetime.now(_dt.timezone.utc)
            + _dt.timedelta(seconds=float(lease_seconds))
        ).isoformat()
        if self._redis_sync is not None:
            try:
                self._redis_sync.hset(
                    f"protea:biel:heartbeat:{job_id}",
                    mapping={"worker_id": worker_id, "lease_expires_at": lease_iso},
                )
            except Exception as exc:
                logger.warning(f"Redis heartbeat skipped for job {job_id}: {exc}")
        if self._pg_engine is not None:
            with self._pg_engine.begin() as conn:
                if progress is not None:
                    res = conn.execute(
                        text(
                            "UPDATE biel_jobs SET lease_expires_at = :lexp, progress = :prog, updated_at = :now "
                            "WHERE job_id = :jid AND worker_id = :wid AND status = :st;"
                        ),
                        {
                            "lexp": lease_iso,
                            "prog": float(max(0.0, min(1.0, progress))),
                            "now": now_iso,
                            "jid": job_id,
                            "wid": worker_id,
                            "st": JobStatus.RUNNING.value,
                        },
                    )
                else:
                    res = conn.execute(
                        text(
                            "UPDATE biel_jobs SET lease_expires_at = :lexp, updated_at = :now "
                            "WHERE job_id = :jid AND worker_id = :wid AND status = :st;"
                        ),
                        {
                            "lexp": lease_iso,
                            "now": now_iso,
                            "jid": job_id,
                            "wid": worker_id,
                            "st": JobStatus.RUNNING.value,
                        },
                    )
                return self._record_heartbeat_result(res.rowcount == 1)
        with self._lock:
            conn = self._connect()
            try:
                self._ensure_reliability_schema(conn)
                if progress is not None:
                    cur = conn.execute(
                        "UPDATE biel_jobs SET lease_expires_at = ?, progress = ?, updated_at = ? "
                        "WHERE job_id = ? AND worker_id = ? AND status = ?;",
                        (
                            lease_iso,
                            float(max(0.0, min(1.0, progress))),
                            now_iso,
                            job_id,
                            worker_id,
                            JobStatus.RUNNING.value,
                        ),
                    )
                else:
                    cur = conn.execute(
                        "UPDATE biel_jobs SET lease_expires_at = ?, updated_at = ? "
                        "WHERE job_id = ? AND worker_id = ? AND status = ?;",
                        (
                            lease_iso,
                            now_iso,
                            job_id,
                            worker_id,
                            JobStatus.RUNNING.value,
                        ),
                    )
                conn.commit()
                return self._record_heartbeat_result(cur.rowcount == 1)
            finally:
                conn.close()

    def complete_job(
        self,
        job_id: str,
        worker_id: str,
        artifact: ScientificArtifact,
        store=None,
    ) -> Optional[ScientificArtifact]:
        """Persists artifact and marks running job completed if lease owner is still current."""
        target_store = store or artifact_store
        job = self.get_job(job_id)
        if (
            not job
            or job.status != JobStatus.RUNNING
            or (job.worker_id and job.worker_id != worker_id)
        ):
            return None
        artifact.job_id = job_id
        artifact.owner_id = job.owner_id
        artifact.tenant_id = job.tenant_id
        saved_art = target_store.save(artifact)
        now_iso = utc_now_iso()
        if self._pg_engine is not None:
            with self._pg_engine.begin() as conn:
                conn.execute(
                    text(
                        "UPDATE biel_jobs SET status = :st, progress = 1.0, artifact_id = :aid, "
                        "lease_expires_at = NULL, updated_at = :now WHERE job_id = :jid AND worker_id = :wid;"
                    ),
                    {
                        "st": JobStatus.COMPLETED.value,
                        "aid": saved_art.artifact_id,
                        "now": now_iso,
                        "jid": job_id,
                        "wid": worker_id,
                    },
                )
            self._observe_completion(job)
            return saved_art
        with self._lock:
            conn = self._connect()
            try:
                self._ensure_reliability_schema(conn)
                conn.execute(
                    "UPDATE biel_jobs SET status = ?, progress = 1.0, artifact_id = ?, "
                    "lease_expires_at = NULL, updated_at = ? WHERE job_id = ? AND worker_id = ?;",
                    (
                        JobStatus.COMPLETED.value,
                        saved_art.artifact_id,
                        now_iso,
                        job_id,
                        worker_id,
                    ),
                )
                conn.commit()
            finally:
                conn.close()
        self._observe_completion(job)
        return saved_art

    def fail_job(
        self, job_id: str, worker_id: str, error_msg: str, store=None
    ) -> Optional[ScientificJob]:
        """Requeues failed job if retries remain, else moves to terminal FAILED + DLQ."""
        now_iso = utc_now_iso()
        if self._pg_engine is not None:
            requeued = False
            dlq_job: Optional[ScientificJob] = None
            dlq_attempts = 0
            with self._pg_engine.begin() as conn:
                row = conn.execute(
                    text(
                        "SELECT workflow_name, attempts, max_retries, payload_json, owner_id, tenant_id "
                        "FROM biel_jobs WHERE job_id = :jid;"
                    ),
                    {"jid": job_id},
                ).fetchone()
                if not row:
                    return None
                wf, attempts, max_retries, pj, oid, tid = (
                    row[0],
                    int(row[1] or 0),
                    int(row[2] if row[2] is not None else 2),
                    row[3],
                    row[4],
                    row[5],
                )
                if attempts <= max_retries:
                    requeued = True
                    conn.execute(
                        text(
                            "UPDATE biel_jobs SET status = :q, worker_id = NULL, lease_expires_at = NULL, "
                            "error = :err, updated_at = :now WHERE job_id = :jid;"
                        ),
                        {
                            "q": JobStatus.QUEUED.value,
                            "err": error_msg,
                            "now": now_iso,
                            "jid": job_id,
                        },
                    )
                else:
                    conn.execute(
                        text(
                            "UPDATE biel_jobs SET status = :f, worker_id = NULL, lease_expires_at = NULL, "
                            "error = :err, updated_at = :now WHERE job_id = :jid;"
                        ),
                        {
                            "f": JobStatus.FAILED.value,
                            "err": error_msg,
                            "now": now_iso,
                            "jid": job_id,
                        },
                    )
                    dlq_attempts = attempts
                    dlq_job = ScientificJob(
                        job_id=job_id,
                        workflow_name=wf,
                        status=JobStatus.FAILED,
                        payload=json.loads(pj),
                        error=error_msg,
                        owner_id=oid,
                        tenant_id=tid,
                    )
            if requeued:
                self._push_redis_job(job_id, wf)
                BIEL_JOB_RETRIES.labels(workflow_name=wf).inc()
            elif dlq_job is not None:
                BIEL_JOBS_FAILED.labels(workflow_name=wf).inc()
                self._record_dead_letter(dlq_job, dlq_attempts, error_msg)
            return self.get_job(job_id)

        with self._lock:
            conn = self._connect()
            try:
                self._ensure_reliability_schema(conn)
                row = conn.execute(
                    "SELECT workflow_name, COALESCE(attempts, 0), COALESCE(max_retries, 2), payload_json, owner_id, tenant_id "
                    "FROM biel_jobs WHERE job_id = ?;",
                    (job_id,),
                ).fetchone()
                if not row:
                    return None
                wf, attempts, max_retries, pj, oid, tid = (
                    row[0],
                    int(row[1]),
                    int(row[2]),
                    row[3],
                    row[4],
                    row[5],
                )
                requeued = attempts <= max_retries
                new_status = (
                    JobStatus.QUEUED.value if requeued else JobStatus.FAILED.value
                )
                conn.execute(
                    "UPDATE biel_jobs SET status = ?, worker_id = NULL, lease_expires_at = NULL, "
                    "error = ?, updated_at = ? WHERE job_id = ?;",
                    (new_status, error_msg, now_iso, job_id),
                )
                conn.commit()
            finally:
                conn.close()
        if requeued:
            self._push_redis_job(job_id, wf)
            BIEL_JOB_RETRIES.labels(workflow_name=wf).inc()
        else:
            BIEL_JOBS_FAILED.labels(workflow_name=wf).inc()
            self._record_dead_letter(
                ScientificJob(
                    job_id=job_id,
                    workflow_name=wf,
                    status=JobStatus.FAILED,
                    payload=json.loads(pj),
                    error=error_msg,
                    owner_id=oid,
                    tenant_id=tid,
                ),
                attempts,
                error_msg,
            )
        return self.get_job(job_id)

    def reclaim_expired_leases(self, requeue: Optional[bool] = None) -> List[str]:
        should_requeue = self.external_worker_mode if requeue is None else bool(requeue)
        now_iso = utc_now_iso()
        reclaimed: List[str] = []
        if self._pg_engine is not None:
            with self._pg_engine.begin() as conn:
                rows = conn.execute(
                    text(
                        "SELECT job_id, workflow_name, COALESCE(attempts, 0), COALESCE(max_retries, 2) "
                        "FROM biel_jobs WHERE status = :st AND lease_expires_at IS NOT NULL AND lease_expires_at < :now;"
                    ),
                    {"st": JobStatus.RUNNING.value, "now": now_iso},
                ).fetchall()
                for jid, wf, att, max_r in rows:
                    reclaimed.append(jid)
                    if should_requeue and int(att) <= int(max_r):
                        conn.execute(
                            text(
                                "UPDATE biel_jobs SET status = :q, worker_id = NULL, lease_expires_at = NULL, "
                                "error = :err, updated_at = :now WHERE job_id = :jid;"
                            ),
                            {
                                "q": JobStatus.QUEUED.value,
                                "err": "Worker visibility lease expired; requeued.",
                                "now": now_iso,
                                "jid": jid,
                            },
                        )
                        self._push_redis_job(jid, wf)
                    else:
                        conn.execute(
                            text(
                                "UPDATE biel_jobs SET status = :failed, worker_id = NULL, lease_expires_at = NULL, "
                                "error = :err, updated_at = :now WHERE job_id = :jid;"
                            ),
                            {
                                "failed": JobStatus.FAILED.value,
                                "err": "Worker visibility lease expired",
                                "now": now_iso,
                                "jid": jid,
                            },
                        )
            if reclaimed:
                BIEL_LEASE_EXPIRATIONS.inc(len(reclaimed))
            return reclaimed
        with self._lock:
            conn = self._connect()
            try:
                self._ensure_reliability_schema(conn)
                rows = conn.execute(
                    "SELECT job_id, workflow_name, COALESCE(attempts, 0), COALESCE(max_retries, 2) "
                    "FROM biel_jobs WHERE status = ? AND lease_expires_at IS NOT NULL AND lease_expires_at < ?;",
                    (JobStatus.RUNNING.value, now_iso),
                ).fetchall()
                to_push: List[tuple] = []
                for jid, wf, att, max_r in rows:
                    reclaimed.append(jid)
                    if should_requeue and int(att) <= int(max_r):
                        conn.execute(
                            "UPDATE biel_jobs SET status = ?, worker_id = NULL, lease_expires_at = NULL, "
                            "error = ?, updated_at = ? WHERE job_id = ?;",
                            (
                                JobStatus.QUEUED.value,
                                "Worker visibility lease expired; requeued.",
                                now_iso,
                                jid,
                            ),
                        )
                        to_push.append((jid, wf))
                    else:
                        conn.execute(
                            "UPDATE biel_jobs SET status = ?, worker_id = NULL, lease_expires_at = NULL, "
                            "error = ?, updated_at = ? WHERE job_id = ?;",
                            (
                                JobStatus.FAILED.value,
                                "Worker visibility lease expired",
                                now_iso,
                                jid,
                            ),
                        )
                if reclaimed:
                    conn.commit()
            finally:
                conn.close()
        for jid, wf in to_push:
            self._push_redis_job(jid, wf)
        if reclaimed:
            BIEL_LEASE_EXPIRATIONS.inc(len(reclaimed))
        return reclaimed

    def get_job(self, job_id: str) -> Optional[ScientificJob]:
        if self._pg_engine is not None:
            with self._pg_engine.connect() as conn:
                row = conn.execute(
                    text(
                        "SELECT job_id, workflow_name, status, progress, created_at, updated_at, "
                        "payload_json, artifact_id, error, owner_id, tenant_id, worker_id "
                        "FROM biel_jobs WHERE job_id = :jid;"
                    ),
                    {"jid": job_id},
                ).fetchone()
                return self._row_to_job(row) if row else None
        with self._lock:
            conn = self._connect()
            try:
                self._ensure_reliability_schema(conn)
                cur = conn.execute(
                    "SELECT job_id, workflow_name, status, progress, created_at, updated_at, "
                    "payload_json, artifact_id, error, owner_id, tenant_id, worker_id "
                    "FROM biel_jobs WHERE job_id = ?;",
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
                        "SELECT job_id, workflow_name, status, progress, created_at, updated_at, "
                        "payload_json, artifact_id, error, owner_id, tenant_id, worker_id "
                        "FROM biel_jobs ORDER BY created_at DESC LIMIT :lim;"
                    ),
                    {"lim": int(limit)},
                ).fetchall()
                return [self._row_to_job(r) for r in rows]
        with self._lock:
            conn = self._connect()
            try:
                self._ensure_reliability_schema(conn)
                cur = conn.execute(
                    "SELECT job_id, workflow_name, status, progress, created_at, updated_at, "
                    "payload_json, artifact_id, error, owner_id, tenant_id, worker_id "
                    "FROM biel_jobs ORDER BY created_at DESC LIMIT ?;",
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
