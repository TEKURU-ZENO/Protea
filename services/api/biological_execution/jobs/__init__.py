"""BIEL Job Manager with real background execution, status tracking, and cancellation."""

from concurrent.futures import Future, ThreadPoolExecutor
from typing import Any, Callable, Dict, List, Optional
from packages.biological_contracts import JobStatus, ScientificArtifact, ScientificJob
from packages.biological_contracts.contracts import utc_now_iso
from services.api.biological_execution.artifacts import artifact_store


class JobManager:
    """Thread-pool backed scientific job manager tracking live workflow execution."""

    def __init__(self, max_workers: int = 4):
        self._executor = ThreadPoolExecutor(
            max_workers=max_workers, thread_name_prefix="biel-worker"
        )
        self._jobs: Dict[str, ScientificJob] = {}
        self._futures: Dict[str, Future] = {}

    def submit(
        self,
        workflow_name: str,
        payload: Dict[str, Any],
        runner: Callable[[Dict[str, Any], Callable[[float], None]], ScientificArtifact],
    ) -> ScientificJob:
        job = ScientificJob(
            workflow_name=workflow_name,
            status=JobStatus.QUEUED,
            progress=0.0,
            payload=payload,
        )
        self._jobs[job.job_id] = job

        def _update_progress(pct: float) -> None:
            if job.status == JobStatus.CANCELLED:
                raise RuntimeError("Job cancelled by user")
            job.progress = max(0.0, min(1.0, pct))
            job.updated_at = utc_now_iso()

        def _execute() -> None:
            if job.status == JobStatus.CANCELLED:
                return
            job.status = JobStatus.RUNNING
            job.progress = 0.1
            job.updated_at = utc_now_iso()
            try:
                artifact = runner(payload, _update_progress)
                artifact.job_id = job.job_id
                artifact_store.save(artifact)
                if job.status != JobStatus.CANCELLED:
                    job.status = JobStatus.COMPLETED
                    job.progress = 1.0
                    job.artifact_id = artifact.artifact_id
                    job.updated_at = utc_now_iso()
            except Exception as exc:
                if job.status != JobStatus.CANCELLED:
                    job.status = JobStatus.FAILED
                    job.error = str(exc)
                    job.updated_at = utc_now_iso()

        self._futures[job.job_id] = self._executor.submit(_execute)
        return job

    def get_job(self, job_id: str) -> Optional[ScientificJob]:
        return self._jobs.get(job_id)

    def list_jobs(self, limit: int = 50) -> List[ScientificJob]:
        return sorted(self._jobs.values(), key=lambda j: j.created_at, reverse=True)[
            :limit
        ]

    def cancel_job(self, job_id: str) -> Optional[ScientificJob]:
        job = self._jobs.get(job_id)
        if not job:
            return None
        if job.status in (JobStatus.QUEUED, JobStatus.RUNNING):
            fut = self._futures.get(job_id)
            if fut:
                fut.cancel()
            job.status = JobStatus.CANCELLED
            job.updated_at = utc_now_iso()
        return job


job_manager = JobManager()
