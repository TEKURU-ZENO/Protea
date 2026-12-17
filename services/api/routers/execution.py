"""
PROTEA Biological Intelligence Execution Layer (BIEL) API Router
Exposes unified workflow orchestration, durable job tracking, cancellation,
artifact integrity verification, and provenance lineage replay.
"""

from typing import Any, Dict, Optional
from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, Field

from services.api.biological_execution import (
    artifact_store,
    execution_orchestrator,
    job_manager,
)
from services.api.biological_execution.policies import ScientificPolicyError
from services.api.biological_execution.provenance import provenance_tracker

router = APIRouter(
    prefix="/execution", tags=["Biological Intelligence Execution Layer (BIEL)"]
)


class WorkflowRunRequest(BaseModel):
    workflow_name: str = Field(
        ..., description="Registered workflow ID (e.g. 'protein_to_interactome')"
    )
    payload: Dict[str, Any] = Field(default_factory=dict)
    idempotency_key: Optional[str] = Field(
        None, description="Optional idempotency key for deduplicated job submission"
    )
    timeout_seconds: float = Field(120.0, ge=1.0, le=3600.0)


class M1ProteinInteractomeRequest(BaseModel):
    protein_a: str = Field(
        ..., description="Primary protein gene symbol (e.g. BRAF, TP53, EGFR)"
    )
    protein_b: Optional[str] = Field(
        None, description="Optional target partner symbol (e.g. MAP2K1)"
    )
    top_k: int = Field(5, ge=1, le=25)
    sequence: Optional[str] = Field(
        None,
        description="Optional raw amino acid sequence for inductive ESM-2 + GatedDualSAGE encoding",
    )


@router.get(
    "/workflows", summary="List registered end-to-end BIEL scientific workflows"
)
def list_workflows():
    return {"workflows": execution_orchestrator.list_workflows()}


@router.post(
    "/workflows/run",
    summary="Execute a registered BIEL scientific workflow synchronously",
)
def run_workflow_sync(req: WorkflowRunRequest):
    try:
        artifact = execution_orchestrator.run_sync(req.workflow_name, req.payload)
        return artifact.model_dump()
    except KeyError as e:
        raise HTTPException(status_code=404, detail=str(e))
    except (ValueError, ScientificPolicyError) as e:
        raise HTTPException(status_code=400, detail=str(e))
    except RuntimeError as e:
        raise HTTPException(status_code=503, detail=str(e))


@router.post(
    "/m1/protein-to-interactome",
    summary="Run Milestone M1 end-to-end Protein-to-Interactome workflow",
)
def run_m1_demo(req: M1ProteinInteractomeRequest):
    try:
        artifact = execution_orchestrator.run_sync(
            "protein_to_interactome",
            req.model_dump(exclude_none=True),
        )
        return artifact.model_dump()
    except (ValueError, ScientificPolicyError) as e:
        raise HTTPException(status_code=400, detail=str(e))
    except RuntimeError as e:
        raise HTTPException(status_code=503, detail=str(e))


@router.post("/jobs", summary="Submit a durable background scientific workflow job")
def submit_job(req: WorkflowRunRequest):
    try:
        job = execution_orchestrator.submit_job(
            req.workflow_name,
            req.payload,
            idempotency_key=req.idempotency_key,
            timeout_seconds=req.timeout_seconds,
        )
        return job.model_dump()
    except KeyError as e:
        raise HTTPException(status_code=404, detail=str(e))


@router.get("/jobs", summary="List durable tracked scientific jobs")
def list_jobs(limit: int = 25):
    return {"jobs": [j.model_dump() for j in job_manager.list_jobs(limit=limit)]}


@router.get(
    "/jobs/{job_id}", summary="Retrieve status, progress, and artifact link for a job"
)
def get_job(job_id: str):
    job = job_manager.get_job(job_id)
    if not job:
        raise HTTPException(status_code=404, detail=f"Job '{job_id}' not found.")
    return job.model_dump()


@router.post(
    "/jobs/{job_id}/cancel", summary="Cancel an active or queued scientific job"
)
def cancel_job(job_id: str):
    job = job_manager.cancel_job(job_id)
    if not job:
        raise HTTPException(status_code=404, detail=f"Job '{job_id}' not found.")
    return job.model_dump()


@router.get(
    "/artifacts", summary="List persisted content-addressed scientific artifacts"
)
def list_artifacts(limit: int = 25):
    return {"artifacts": artifact_store.list_recent(limit=limit)}


@router.get(
    "/artifacts/{artifact_id}",
    summary="Retrieve a persisted scientific artifact and verify its content hash",
)
def get_artifact(artifact_id: str):
    try:
        art = artifact_store.get(artifact_id)
    except ValueError as e:
        raise HTTPException(status_code=422, detail=str(e))
    if not art:
        raise HTTPException(
            status_code=404, detail=f"Artifact '{artifact_id}' not found."
        )
    return art.model_dump()


@router.get(
    "/artifacts/{artifact_id}/replay",
    summary="Verify artifact integrity and replay full provenance lineage chain",
)
def replay_artifact(artifact_id: str):
    try:
        art = artifact_store.get(artifact_id)
    except ValueError as e:
        raise HTTPException(status_code=422, detail=str(e))
    if not art:
        raise HTTPException(
            status_code=404, detail=f"Artifact '{artifact_id}' not found."
        )
    return {
        "artifact_id": art.artifact_id,
        "integrity_verified": artifact_store.verify_integrity(art),
        "lineage_chain": provenance_tracker.replay_chain(art.provenance.trace_id),
    }
