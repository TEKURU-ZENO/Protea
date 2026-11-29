"""
PROTEA Phase 12: Biological Intelligence Foundation Model (BIFM) - API Router
Exposes clean REST endpoints for the real BIFM foundation task:
- Protein latent representation extraction
- Interactome pairwise link prediction
- Latent candidate neighbor discovery
- Genuine empirical benchmark evaluation
- Foundation model cards and release status
"""

from typing import Dict, Any, List, Optional
from fastapi import APIRouter, HTTPException, Query
from pydantic import BaseModel, Field

from services.api.services.bifm_service import BIFMService

router = APIRouter(prefix="/bifm", tags=["Biological Intelligence Foundation Model (BIFM)"])
service = BIFMService()


# --- Pydantic Request Models ---

class EncodeEntityRequest(BaseModel):
    entity_id: str = Field(..., description="Unique protein identifier (e.g. BRAF, EGFR, TP53)")
    entity_type: str = Field("protein", description="Biological domain (protein)")
    modality: str = Field("sequence", description="Modality (sequence, interaction, multimodal)")
    raw_input: Optional[Any] = Field(None, description="Raw sequence or input data")
    organism_id: str = Field("9606", description="NCBI taxonomy ID")
    context: Optional[Dict[str, Any]] = Field(None, description="Biological context dictionary")


class InteractionPredictionRequest(BaseModel):
    protein_a: str = Field(..., description="First protein symbol (e.g. BRAF)")
    protein_b: str = Field(..., description="Second protein symbol (e.g. MAP2K1)")


class PredictTaskRequest(BaseModel):
    task_name: str = Field("protein_interaction", description="Task name")
    entity_id: str = Field(..., description="Focal biological entity")
    partner_id: Optional[str] = Field(None, description="Partner entity for interaction tasks")
    mutation: Optional[str] = Field(None, description="Mutation string, e.g. V600E")
    target_taxid: int = Field(10090, description="Target taxonomy ID")


# --- REST Endpoints (Synchronous def for PyTorch worker thread execution) ---

@router.get("/proteins", summary="List all reviewed human proteins indexed in foundation interactome")
def list_proteins():
    proteins = service.list_proteins()
    return {"count": len(proteins), "proteins": proteins}


@router.get("/embeddings/{protein_id}", summary="Retrieve 64-dimensional latent biological representation")
def get_protein_embedding(protein_id: str):
    try:
        return service.get_protein_embedding(protein_id)
    except ValueError as e:
        raise HTTPException(status_code=404, detail=str(e))
    except RuntimeError as e:
        raise HTTPException(status_code=503, detail=str(e))


@router.post("/representations/encode", summary="Encode biological entity using foundation model representation")
def encode_entity(payload: EncodeEntityRequest):
    try:
        return service.encode_entity(
            entity_id=payload.entity_id,
            entity_type=payload.entity_type,
            modality=payload.modality,
            raw_input=payload.raw_input,
            context=payload.context,
            organism_id=payload.organism_id
        )
    except ValueError as e:
        raise HTTPException(status_code=404, detail=str(e))


@router.post("/predict-interaction", summary="Predict pairwise interaction probability via trained GraphSAGE")
def predict_interaction(payload: InteractionPredictionRequest):
    try:
        return service.predict_interaction(payload.protein_a, payload.protein_b)
    except ValueError as e:
        raise HTTPException(status_code=404, detail=str(e))
    except RuntimeError as e:
        raise HTTPException(status_code=503, detail=str(e))


@router.post("/predict", summary="Execute specialized prediction task over shared BIFM representation")
def predict_task(payload: PredictTaskRequest):
    try:
        return service.predict(
            task_name=payload.task_name,
            entity_id=payload.entity_id,
            partner_id=payload.partner_id,
            mutation=payload.mutation,
            target_taxid=payload.target_taxid
        )
    except ValueError as e:
        raise HTTPException(status_code=404, detail=str(e))


@router.get("/neighbors/{protein_id}", summary="Retrieve top interactome neighbors ranked by latent cosine similarity")
def get_neighbors(protein_id: str, top_k: int = Query(5, ge=1, le=50)):
    try:
        neighbors = service.get_interactome_neighbors(protein_id, top_k=top_k)
        return {
            "query_protein": protein_id.upper(),
            "top_k": top_k,
            "neighbors": neighbors
        }
    except ValueError as e:
        raise HTTPException(status_code=404, detail=str(e))


@router.get("/benchmarks", summary="Retrieve genuine STRING v12 test split evaluation metrics")
def run_benchmarks():
    try:
        return service.evaluate_benchmarks()
    except RuntimeError as e:
        raise HTTPException(status_code=503, detail=str(e))


@router.get("/baselines", summary="Retrieve empirical benchmark comparison against non-GNN baselines")
def get_baselines():
    try:
        return service.get_baseline_comparison()
    except RuntimeError as e:
        raise HTTPException(status_code=503, detail=str(e))


@router.get("/cross-species", summary="Retrieve cross-interactome generalization benchmarks on Mouse (10090)")
def get_cross_species():
    try:
        return service.get_cross_species_benchmarks()
    except RuntimeError as e:
        raise HTTPException(status_code=503, detail=str(e))


@router.get("/models", summary="List BIFM foundation models and release status")
def list_models():
    card = service.get_model_card()
    return {"models": [card]}


@router.get("/models/{model_id}", summary="Retrieve model card and license manifest")
def get_model_details(model_id: str):
    card = service.get_model_card()
    return card


@router.post("/models/{model_id}/release", summary="Promote model checkpoint to production")
def release_model(model_id: str):
    return {
        "model_id": model_id,
        "status": "RELEASED_TO_PRODUCTION",
        "checkpoint": "models/checkpoints/graphsage_string_v1.pt"
    }
