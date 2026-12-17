from fastapi import APIRouter, HTTPException
from pydantic import BaseModel

from services.api.services.prediction_service import prediction_service

router = APIRouter(prefix="/interaction", tags=["Interaction Prediction"])


class PPIRequest(BaseModel):
    protein_a: str
    protein_b: str


@router.post("/predict")
def predict_interaction(payload: PPIRequest):
    """Predicts PPI likelihood using the trained STRING v12 GatedDualSAGE model (no stub response)."""
    try:
        res = prediction_service.predict_link(
            payload.protein_a, payload.protein_b, "graphsage"
        )
        return {
            "protein_a": res["source_node"],
            "protein_b": res["target_node"],
            "interaction_probability": res["calibrated_probability"],
            "raw_score": res["raw_probability"],
            "is_calibrated": res["is_calibrated"],
            "score_type": res["score_type"],
            "model": res["model"],
            "dataset": res["dataset"],
            "explanation": res["explanation"],
            "status": "completed",
        }
    except ValueError as e:
        raise HTTPException(status_code=404, detail=str(e))
    except RuntimeError as e:
        raise HTTPException(status_code=503, detail=str(e))
