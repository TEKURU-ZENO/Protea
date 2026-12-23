"""BIEL Execution Orchestrator."""

from typing import Any, Dict, List, Optional
from packages.biological_contracts import ScientificArtifact, ScientificJob
from services.api.biological_execution.artifacts import artifact_store
from services.api.biological_execution.jobs import job_manager
from services.api.biological_execution.policies import policy_gate
from services.api.biological_execution.workflows import WORKFLOW_REGISTRY


class ExecutionOrchestrator:
    """Dispatches synchronous or asynchronous scientific workflows with full provenance and persistence."""

    def list_workflows(self) -> List[Dict[str, Any]]:
        return [
            {
                "workflow_name": name,
                "title": spec["title"],
                "engines": spec["engines"],
                "required_inputs": spec["required_inputs"],
            }
            for name, spec in WORKFLOW_REGISTRY.items()
        ]

    def run_sync(
        self,
        workflow_name: str,
        payload: Dict[str, Any],
        owner_id: Optional[str] = None,
        tenant_id: Optional[str] = None,
    ) -> ScientificArtifact:
        if workflow_name not in WORKFLOW_REGISTRY:
            raise KeyError(f"Workflow '{workflow_name}' is not registered in BIEL.")
        runner = WORKFLOW_REGISTRY[workflow_name]["runner"]
        artifact = runner(payload, None)
        artifact.owner_id = owner_id
        artifact.tenant_id = tenant_id
        policy_gate.validate_artifact(artifact)
        return artifact_store.save(artifact)

    def submit_job(
        self,
        workflow_name: str,
        payload: Dict[str, Any],
        idempotency_key: Optional[str] = None,
        timeout_seconds: float = 120.0,
        owner_id: Optional[str] = None,
        tenant_id: Optional[str] = None,
    ) -> ScientificJob:
        if workflow_name not in WORKFLOW_REGISTRY:
            raise KeyError(f"Workflow '{workflow_name}' is not registered in BIEL.")
        runner = WORKFLOW_REGISTRY[workflow_name]["runner"]
        return job_manager.submit(
            workflow_name,
            payload,
            runner,
            idempotency_key=idempotency_key,
            timeout_seconds=timeout_seconds,
            owner_id=owner_id,
            tenant_id=tenant_id,
        )


execution_orchestrator = ExecutionOrchestrator()
