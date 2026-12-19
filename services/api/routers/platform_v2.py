"""
PROTEA Master Blueprint API Router (/api/v1/platform/*)
Exposes unified endpoints across Data Foundation 2.0, UBKG 2.0, PIE 2.0, PIM-1..10,
SAII, CAIE, SBI, CPIE, MTIE 2.0, EDALE, ABDE 2.0 Flagship Investigation, Unified BIFM,
L0-L4 Maturity Governance, and Master Scientific Validation Benchmarks.
"""

from __future__ import annotations

import json
import os
from typing import Any, Dict, List, Optional

from fastapi import APIRouter, HTTPException, Request
from pydantic import BaseModel, Field

from services.api.core.security import extract_principal

from packages.biological_contracts import ContextRecord, MaturityLevel
from pipelines.data_foundation.registry import data_foundation
from graph.knowledge_graph.ubkg2 import ubkg_v2
from ai.protein_intelligence.representation import pie_v2
from ai.protein_interaction.taxonomy import INTERACTION_TAXONOMY_SPECS
from ai.protein_interaction.pim_suite import PIMPolicyViolation, pim_suite
from ai.structure_intelligence.engine import saii_engine
from ai.context_interactome.engine import caie_engine
from ai.spatiotemporal.engine import sbi_engine
from ai.causal_perturbation.engine import cpie_engine
from ai.mutation_therapeutics.v2_pipeline import mtie_v2
from ai.experimental_design.engine import edale_engine
from ai.bifm.unified_foundation import unified_bifm
from ai.bifm.governance import governance_registry
from services.api.biological_execution import execution_orchestrator

router = APIRouter(
    prefix="/platform", tags=["PROTEA Unified Platform v2 (Master Blueprint)"]
)


class ContextPayload(BaseModel):
    organism_taxid: int = 9606
    tissue: Optional[str] = None
    cell_type: Optional[str] = None
    disease: Optional[str] = None
    subcellular_location: Optional[str] = None
    abundance_a: Optional[float] = None
    abundance_b: Optional[float] = None
    ptm_state: Optional[str] = None
    treatment: Optional[str] = None
    timepoint_hours: Optional[float] = None


class PairQueryRequest(BaseModel):
    protein_a: str
    protein_b: str
    context: Optional[ContextPayload] = None


class ComplexQueryRequest(BaseModel):
    subunits: List[str] = Field(..., min_length=2)


class KineticsQueryRequest(BaseModel):
    protein_a: str
    protein_b: str
    kon_per_M_s: Optional[float] = None
    koff_per_s: Optional[float] = None
    assay_source: Optional[str] = None
    from_binary_ppi_score: bool = False


class StructureInterfaceRequest(BaseModel):
    protein_a: str
    protein_b: str
    pdb_a: Optional[str] = None
    pdb_b: Optional[str] = None


class TemporalTrajectoryRequest(BaseModel):
    proteins: List[str] = Field(..., min_length=2)
    timepoints_hours: List[float] = Field(
        default_factory=lambda: [0.0, 2.0, 12.0, 24.0]
    )
    tissue: str = "Lung"
    treatment: Optional[str] = None


class SpatialAnalysisRequest(BaseModel):
    cell_coordinates: List[Dict[str, Any]] = Field(..., min_length=3)
    radius_um: float = 50.0


class CausalInterveneRequest(BaseModel):
    target_protein: str
    intervention_type: str = "inhibition"
    magnitude: float = 0.85
    context: Optional[ContextPayload] = None


class MTIEv2Request(BaseModel):
    gene_symbol: str
    wildtype_aa: str
    position: int
    mutant_aa: str
    context: Optional[ContextPayload] = None
    candidate_partners: Optional[List[str]] = None


class EDALEDesignRequest(BaseModel):
    hypotheses: List[Dict[str, Any]] = Field(..., min_length=2)
    cost_weight_lambda: float = 0.08


class EDALEUpdateRequest(BaseModel):
    prior_probabilities: List[float]
    likelihood_positive: List[float]
    observed_positive: bool


class FlagshipDiscoveryRequest(BaseModel):
    protein_symbol: str = "EGFR"
    partner_symbol: str = "GRB2"
    wildtype_aa: str = "T"
    position: int = 790
    mutant_aa: str = "M"
    tissue: str = "Lung"
    cell_type: str = "epithelial"
    treatment: str = "Osimertinib"
    sequence: Optional[str] = None


class MaturityPromoteRequest(BaseModel):
    model_id: str
    target_level: MaturityLevel
    approved_by: str = Field(..., min_length=2)
    rationale: str = Field(..., min_length=5)
    reviewer_role: str = "scientific_reviewer"
    evidence_tier: str = "prototype_engineering_benchmark"
    dataset_version: str = ""
    benchmark_version: str = ""
    checkpoint_sha256: Optional[str] = None


class MaturityRollbackRequest(BaseModel):
    model_id: str
    approved_by: str = Field(..., min_length=2)
    rationale: str = Field(..., min_length=5)


@router.get("/taxonomy")
def get_taxonomy_and_governance():
    return {
        "interaction_categories": INTERACTION_TAXONOMY_SPECS,
        "governance_cards": governance_registry.list_cards(),
    }


@router.get("/protein/{gene_symbol}")
def resolve_protein_multiscale(gene_symbol: str):
    try:
        rec = data_foundation.resolve_protein(gene_symbol)
        domains = [d.model_dump() for d in data_foundation.get_domains(gene_symbol)]
        complexes = data_foundation.get_complexes_for_protein(gene_symbol)
        lineage = ubkg_v2.query_protein_lineage(gene_symbol)
        pie_profile = (
            pie_v2.build_multiscale_profile(gene_symbol) if rec.sequence else None
        )
        return {
            "protein_record": rec.model_dump(),
            "domains": domains,
            "complexes": complexes,
            "ubkg_v2_lineage": lineage,
            "pie_v2_profile": pie_profile,
        }
    except ValueError as e:
        raise HTTPException(status_code=404, detail=str(e))


@router.post("/interaction/pim-intelligence")
def run_pim10_intelligence(req: PairQueryRequest):
    ctx = ContextRecord(**req.context.model_dump()) if req.context else None
    try:
        return pim_suite.pim10_full_interaction_intelligence(
            req.protein_a, req.protein_b, context=ctx
        )
    except ValueError as e:
        raise HTTPException(status_code=404, detail=str(e))


@router.post("/interaction/complex")
def analyze_complex_assembly(req: ComplexQueryRequest):
    try:
        return pim_suite.pim4_complex_assembly(req.subunits)
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))


@router.post("/interaction/kinetics")
def evaluate_affinity_kinetics(req: KineticsQueryRequest):
    try:
        return pim_suite.pim5_affinity_kinetics(
            req.protein_a,
            req.protein_b,
            kon_per_M_s=req.kon_per_M_s,
            koff_per_s=req.koff_per_s,
            assay_source=req.assay_source,
            from_binary_ppi_score=req.from_binary_ppi_score,
        )
    except (PIMPolicyViolation, ValueError) as e:
        raise HTTPException(status_code=400, detail=str(e))


@router.post("/structure/interface")
def evaluate_structural_interface(req: StructureInterfaceRequest):
    return saii_engine.evaluate_interface_compatibility(
        req.protein_a, req.protein_b, pdb_a=req.pdb_a, pdb_b=req.pdb_b
    )


@router.post("/context/predict")
def predict_contextual_ppi(req: PairQueryRequest):
    ctx = ContextRecord(**req.context.model_dump()) if req.context else ContextRecord()
    return caie_engine.predict_contextual_interaction(
        req.protein_a, req.protein_b, context=ctx
    )


@router.post("/spatiotemporal/trajectory")
def compute_temporal_trajectory(req: TemporalTrajectoryRequest):
    return sbi_engine.build_temporal_interactome_trajectory(
        req.proteins, req.timepoints_hours, tissue=req.tissue, treatment=req.treatment
    )


@router.post("/spatiotemporal/spatial")
def analyze_spatial_niche(req: SpatialAnalysisRequest):
    try:
        return sbi_engine.analyze_spatial_microenvironment(
            req.cell_coordinates, radius_um=req.radius_um
        )
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))


@router.post("/causal/intervene")
def run_causal_intervention(req: CausalInterveneRequest):
    ctx = ContextRecord(**req.context.model_dump()) if req.context else None
    try:
        return cpie_engine.simulate_do_intervention(
            req.target_protein,
            intervention_type=req.intervention_type,
            magnitude=req.magnitude,
            context=ctx,
        )
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))


@router.post("/mutation/mtie-v2")
def run_mtie_v2(req: MTIEv2Request):
    ctx = ContextRecord(**req.context.model_dump()) if req.context else None
    return mtie_v2.analyze_variant_end_to_end(
        req.gene_symbol,
        req.wildtype_aa,
        req.position,
        req.mutant_aa,
        context=ctx,
        candidate_partners=req.candidate_partners,
    )


@router.post("/edale/design")
def rank_edale_experiments(req: EDALEDesignRequest):
    try:
        return edale_engine.rank_experiments(
            req.hypotheses, cost_weight_lambda=req.cost_weight_lambda
        )
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))


@router.post("/edale/update")
def update_edale_posterior(req: EDALEUpdateRequest):
    return edale_engine.ingest_experimental_result(
        req.prior_probabilities, req.likelihood_positive, req.observed_positive
    )


@router.post("/discovery/flagship")
def run_flagship_discovery(req: FlagshipDiscoveryRequest):
    try:
        artifact = execution_orchestrator.run_sync(
            "flagship_discovery", req.model_dump(exclude_none=True)
        )
        return artifact.model_dump()
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))


@router.get("/governance/models")
def list_governance_models():
    return {"models": governance_registry.list_cards()}


@router.post("/governance/promote")
def promote_governance_model(req: MaturityPromoteRequest, request: Request = None):
    req_roles = (
        frozenset({"release_engineer", "admin"})
        if req.target_level == MaturityLevel.L4_PRODUCTION_RELEASED
        else frozenset({"scientific_reviewer", "release_engineer", "admin"})
    )
    principal = extract_principal(request, required_roles=req_roles)
    eff_approver = req.approved_by
    eff_role = req.reviewer_role
    if principal is not None:
        if req.approved_by.strip() and req.approved_by.strip() != principal.user_id:
            raise HTTPException(
                status_code=403,
                detail="Impersonation blocked: approved_by must match authenticated Bearer principal.",
            )
        if (
            req.reviewer_role.strip()
            and req.reviewer_role.strip() != principal.role
            and principal.role != "admin"
        ):
            raise HTTPException(
                status_code=403,
                detail="Role escalation blocked: reviewer_role must match authenticated Bearer role.",
            )
        eff_approver = principal.user_id
        eff_role = principal.role

    # Two-person separation check on L4 production release
    if req.target_level == MaturityLevel.L4_PRODUCTION_RELEASED:
        prior_l3 = [
            ev
            for ev in governance_registry.list_audit_events(
                model_id=req.model_id, limit=25
            )
            if ev.get("action") == "PROMOTE"
            and ev.get("new_level") == MaturityLevel.L3_INDEPENDENTLY_VALIDATED.value
        ]
        if (
            prior_l3
            and prior_l3[0]["approved_by"].strip().lower()
            == eff_approver.strip().lower()
        ):
            raise HTTPException(
                status_code=403,
                detail="Two-person rule violation: L4 release_engineer must be distinct from the L3 scientific_reviewer.",
            )

    try:
        return governance_registry.promote_maturity(
            req.model_id,
            req.target_level,
            eff_approver,
            req.rationale,
            reviewer_role=eff_role,
            evidence_tier=req.evidence_tier,
            dataset_version=req.dataset_version,
            benchmark_version=req.benchmark_version,
            checkpoint_sha256=req.checkpoint_sha256,
        )
    except KeyError as e:
        raise HTTPException(status_code=404, detail=str(e))
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))


@router.post("/governance/rollback")
def rollback_governance_model(req: MaturityRollbackRequest, request: Request = None):
    principal = extract_principal(
        request, required_roles=frozenset({"release_engineer", "admin"})
    )
    eff_approver = req.approved_by
    if principal is not None:
        if req.approved_by.strip() and req.approved_by.strip() != principal.user_id:
            raise HTTPException(
                status_code=403,
                detail="Impersonation blocked: approved_by must match authenticated Bearer principal.",
            )
        eff_approver = principal.user_id
    try:
        return governance_registry.rollback_maturity(
            req.model_id, eff_approver, req.rationale
        )
    except KeyError as e:
        raise HTTPException(status_code=404, detail=str(e))
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))


@router.get("/governance/audit")
def get_governance_audit_events(model_id: Optional[str] = None, limit: int = 50):
    return {
        "events": governance_registry.list_audit_events(model_id=model_id, limit=limit)
    }


@router.get("/governance/audit/export")
def export_governance_audit_ledger():
    return governance_registry.export_immutable_audit_ledger()


@router.post("/fusion/encode")
def fuse_multimodal_protein(protein_symbol: str, drop_interactome: bool = False):
    try:
        return unified_bifm.fuse_protein_modalities(
            protein_symbol, drop_interactome=drop_interactome
        )
    except ValueError as e:
        raise HTTPException(status_code=404, detail=str(e))


@router.get("/benchmarks/master")
def run_master_blueprint_benchmarks():
    caie_res = caie_engine.benchmark_context_generalization()
    cpie_res = cpie_engine.benchmark_heldout_perturbations()
    edale_res = edale_engine.benchmark_active_learning()
    bifm_res = unified_bifm.benchmark_cross_modal_transfer()
    all_passed = all(
        [
            caie_res["passed"],
            cpie_res["passed"],
            edale_res["passed"],
            bifm_res["passed"],
        ]
    )
    report = {
        "benchmark_id": "SCIV-15_Master_Blueprint_Validation",
        "evidence_tier": "prototype_engineering_benchmark",
        "independent_biological_validation": False,
        "scientific_caveat": (
            "These metrics verify software integration and prototype biological priors only; "
            "independent empirical replication on protein/family/tissue/perturbation-disjoint splits is required before L3 promotion."
        ),
        "caie_context_generalization": caie_res,
        "cpie_heldout_perturbations": cpie_res,
        "edale_active_learning": edale_res,
        "unified_bifm_cross_modal_transfer": bifm_res,
        "all_passed": all_passed,
    }
    os.makedirs("data/benchmarks", exist_ok=True)
    with open(
        "data/benchmarks/sciv15_master_validation.json",
        "w",
        encoding="utf-8",
        newline="\n",
    ) as f:
        f.write(json.dumps(report, indent=2) + "\n")
    return report
