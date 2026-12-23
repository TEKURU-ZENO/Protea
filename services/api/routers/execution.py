"""
PROTEA Biological Intelligence Execution Layer (BIEL) API Router
Exposes unified workflow orchestration, durable job tracking, cancellation,
artifact integrity verification, and provenance lineage replay.
"""

from typing import Any, Dict, Optional
from fastapi import APIRouter, HTTPException, Request
from pydantic import BaseModel, Field

from services.api.biological_execution import (
    artifact_store,
    execution_orchestrator,
    job_manager,
)
from services.api.biological_execution.policies import ScientificPolicyError
from services.api.biological_execution.provenance import provenance_tracker
from services.api.core.security import assert_resource_access, extract_principal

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


_EXEC_ROLES = frozenset(
    {"researcher", "scientific_reviewer", "release_engineer", "admin"}
)


@router.get(
    "/workflows", summary="List registered end-to-end BIEL scientific workflows"
)
def list_workflows(request: Request = None):
    extract_principal(request, required_roles=_EXEC_ROLES)
    return {"workflows": execution_orchestrator.list_workflows()}


@router.post(
    "/workflows/run",
    summary="Execute a registered BIEL scientific workflow synchronously",
)
def run_workflow_sync(req: WorkflowRunRequest, request: Request = None):
    principal = extract_principal(request, required_roles=_EXEC_ROLES)
    try:
        artifact = execution_orchestrator.run_sync(
            req.workflow_name,
            req.payload,
            owner_id=principal.user_id if principal else None,
            tenant_id=principal.tenant_id if principal else None,
        )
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
def run_m1_demo(req: M1ProteinInteractomeRequest, request: Request = None):
    principal = extract_principal(request, required_roles=_EXEC_ROLES)
    try:
        artifact = execution_orchestrator.run_sync(
            "protein_to_interactome",
            req.model_dump(exclude_none=True),
            owner_id=principal.user_id if principal else None,
            tenant_id=principal.tenant_id if principal else None,
        )
        return artifact.model_dump()
    except (ValueError, ScientificPolicyError) as e:
        raise HTTPException(status_code=400, detail=str(e))
    except RuntimeError as e:
        raise HTTPException(status_code=503, detail=str(e))


@router.post("/jobs", summary="Submit a durable background scientific workflow job")
def submit_job(req: WorkflowRunRequest, request: Request = None):
    principal = extract_principal(
        request,
        required_roles=frozenset(
            {"researcher", "scientific_reviewer", "release_engineer", "admin"}
        ),
    )
    try:
        job = execution_orchestrator.submit_job(
            req.workflow_name,
            req.payload,
            idempotency_key=req.idempotency_key,
            timeout_seconds=req.timeout_seconds,
            owner_id=principal.user_id if principal else None,
            tenant_id=principal.tenant_id if principal else None,
        )
        return job.model_dump()
    except KeyError as e:
        raise HTTPException(status_code=404, detail=str(e))


@router.get("/jobs", summary="List durable tracked scientific jobs")
def list_jobs(limit: int = 25, request: Request = None):
    principal = extract_principal(request, required_roles=_EXEC_ROLES)
    jobs = job_manager.list_jobs(limit=limit)
    if principal is not None and principal.role != "admin":
        filtered = []
        for j in jobs:
            if (
                j.tenant_id
                and principal.tenant_id
                and j.tenant_id != principal.tenant_id
            ):
                continue
            if (
                principal.role != "scientific_reviewer"
                and j.owner_id
                and j.owner_id != principal.user_id
            ):
                continue
            filtered.append(j)
        jobs = filtered
    return {"jobs": [j.model_dump() for j in jobs]}


@router.get(
    "/jobs/dead-letter",
    summary="List jobs moved to Dead-Letter Queue after exhausting retries",
)
def list_dead_letter_jobs(limit: int = 50, request: Request = None):
    extract_principal(request, required_roles=_EXEC_ROLES)
    return {"dead_letter_jobs": job_manager.list_dead_letter_jobs(limit=limit)}


@router.post(
    "/jobs/reclaim-expired", summary="Reclaim expired worker visibility leases"
)
def reclaim_expired_leases(request: Request = None):
    extract_principal(
        request,
        required_roles=frozenset({"release_engineer", "admin"}),
    )
    reclaimed = job_manager.reclaim_expired_leases()
    return {"reclaimed_job_ids": reclaimed, "count": len(reclaimed)}


@router.get(
    "/jobs/{job_id}", summary="Retrieve status, progress, and artifact link for a job"
)
def get_job(job_id: str, request: Request = None):
    principal = extract_principal(request, required_roles=_EXEC_ROLES)
    job = job_manager.get_job(job_id)
    if not job:
        raise HTTPException(status_code=404, detail=f"Job '{job_id}' not found.")
    assert_resource_access(principal, job.owner_id, job.tenant_id)
    return job.model_dump()


@router.post(
    "/jobs/{job_id}/cancel", summary="Cancel an active or queued scientific job"
)
def cancel_job(job_id: str, request: Request = None):
    principal = extract_principal(
        request,
        required_roles=frozenset(
            {"researcher", "scientific_reviewer", "release_engineer", "admin"}
        ),
    )
    existing = job_manager.get_job(job_id)
    if not existing:
        raise HTTPException(status_code=404, detail=f"Job '{job_id}' not found.")
    assert_resource_access(principal, existing.owner_id, existing.tenant_id)
    job = job_manager.cancel_job(job_id)
    return job.model_dump()


@router.get(
    "/artifacts", summary="List persisted content-addressed scientific artifacts"
)
def list_artifacts(limit: int = 25, request: Request = None):
    principal = extract_principal(request, required_roles=_EXEC_ROLES)
    arts = artifact_store.list_recent(limit=limit)
    if principal is not None and principal.role != "admin":
        filtered = []
        for a in arts:
            if (
                a.get("tenant_id")
                and principal.tenant_id
                and a.get("tenant_id") != principal.tenant_id
            ):
                continue
            if (
                principal.role != "scientific_reviewer"
                and a.get("owner_id")
                and a.get("owner_id") != principal.user_id
            ):
                continue
            filtered.append(a)
        arts = filtered
    return {"artifacts": arts}


@router.get(
    "/artifacts/{artifact_id}",
    summary="Retrieve a persisted scientific artifact and verify its content hash",
)
def get_artifact(artifact_id: str, request: Request = None):
    principal = extract_principal(request, required_roles=_EXEC_ROLES)
    try:
        art = artifact_store.get(artifact_id)
    except ValueError as e:
        raise HTTPException(status_code=422, detail=str(e))
    if not art:
        raise HTTPException(
            status_code=404, detail=f"Artifact '{artifact_id}' not found."
        )
    assert_resource_access(principal, art.owner_id, art.tenant_id)
    return art.model_dump()


@router.get(
    "/artifacts/{artifact_id}/replay",
    summary="Verify artifact integrity and replay full provenance lineage chain",
)
def replay_artifact(artifact_id: str, request: Request = None):
    principal = extract_principal(request, required_roles=_EXEC_ROLES)
    try:
        art = artifact_store.get(artifact_id)
    except ValueError as e:
        raise HTTPException(status_code=422, detail=str(e))
    if not art:
        raise HTTPException(
            status_code=404, detail=f"Artifact '{artifact_id}' not found."
        )
    assert_resource_access(principal, art.owner_id, art.tenant_id)
    return {
        "artifact_id": art.artifact_id,
        "integrity_verified": artifact_store.verify_integrity(art),
        "lineage_chain": provenance_tracker.replay_chain(art.provenance.trace_id),
    }
