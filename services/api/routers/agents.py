from fastapi import APIRouter, HTTPException
from pydantic import BaseModel

from services.api.services.ai_scientist_service import ai_scientist_service

router = APIRouter(prefix="/agents", tags=["AI Scientist"])


class GoalRequest(BaseModel):
    research_goal: str


@router.post("/orchestrate")
def orchestrate_swarm(payload: GoalRequest):
    """Routes research goal to the live Phase 9 AI Scientist investigation service (no stub response)."""
    goal = payload.research_goal.strip()
    if not goal:
        raise HTTPException(status_code=400, detail="research_goal must not be empty.")
    executed = ai_scientist_service.run_full_investigation(
        research_question=goal,
        auto_approve_simulation=True,
    )
    inv_id = executed.get("investigation_id")
    hypotheses_count = 0
    for item in executed.get("trajectory", []):
        hyps = item.get("result", {}).get("hypotheses")
        if isinstance(hyps, dict):
            hypotheses_count = int(hyps.get("total_hypotheses", 0))
            break
    return {
        "goal": goal,
        "investigation_id": inv_id,
        "final_state": executed.get("final_state"),
        "total_steps_executed": executed.get("total_steps_executed", 0),
        "hypotheses_count": hypotheses_count,
        "investigation": executed,
    }
