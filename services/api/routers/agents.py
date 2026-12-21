from fastapi import APIRouter, HTTPException, Request
from pydantic import BaseModel

from services.api.core.security import extract_principal
from services.api.services.ai_scientist_service import ai_scientist_service

router = APIRouter(prefix="/agents", tags=["AI Scientist"])


class GoalRequest(BaseModel):
    research_goal: str


@router.post("/orchestrate")
def orchestrate_swarm(payload: GoalRequest, request: Request = None):
    extract_principal(
        request,
        required_roles=frozenset(
            {"researcher", "scientific_reviewer", "release_engineer", "admin"}
        ),
    )
    """
    Routes a research goal to Phase 9 AI Scientist up to the Human Approval Gate.
    Consequential simulation execution requires explicit separate approval via
    POST /api/v1/research/step with user_approved=true.
    """
    goal = payload.research_goal.strip()
    if not goal:
        raise HTTPException(status_code=400, detail="research_goal must not be empty.")
    executed = ai_scientist_service.run_full_investigation(
        research_question=goal,
        auto_approve_simulation=False,
    )
    inv_id = executed.get("investigation_id")
    hypotheses_count = 0
    for item in executed.get("trajectory", []):
        hyps = item.get("result", {}).get("hypotheses")
        if isinstance(hyps, dict):
            hypotheses_count = int(hyps.get("total_hypotheses", 0))
            break
    final_state = executed.get("final_state")
    return {
        "goal": goal,
        "investigation_id": inv_id,
        "final_state": final_state,
        "status": (
            "awaiting_human_approval"
            if final_state == "HUMAN_APPROVAL_PENDING"
            else "completed"
        ),
        "requires_explicit_approval": final_state == "HUMAN_APPROVAL_PENDING",
        "approval_endpoint": "/api/v1/research/step",
        "total_steps_executed": executed.get("total_steps_executed", 0),
        "hypotheses_count": hypotheses_count,
        "investigation": executed,
    }
