"""
BIEL Registered Scientific Workflows
Connects PIE, UBKG, IPE/BIFM, PaIE, and CSE through typed contracts and provenance envelopes.
"""

import hashlib
import os
from typing import Any, Callable, Dict, List, Optional

from packages.biological_contracts import (
    BiologicalContext,
    BiologicalEntityRef,
    DatasetRef,
    EvidenceClass,
    EvidenceRef,
    ModelRef,
    PredictionResult,
    ScientificArtifact,
    UncertaintyEstimate,
)
from services.api.biological_execution.policies import policy_gate
from services.api.biological_execution.provenance import provenance_tracker

STRING_DATASET_REF = DatasetRef(
    dataset_id="string_v12_9606_physical_2000",
    source_database="STRING v12",
    version="12.0",
    release_date="2023-07-26",
    license="CC-BY-4.0",
    url="https://string-db.org/",
)


def _file_sha256_prefix(path: str) -> Optional[str]:
    if not os.path.exists(path):
        return None
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()[:16]


def run_protein_to_interactome_m1(
    payload: Dict[str, Any],
    on_progress: Optional[Callable[[float], None]] = None,
) -> ScientificArtifact:
    """
    Milestone M1 End-to-End Workflow:
    Ingest protein -> Encode sequence (PIE) -> Graph neighborhood retrieval (UBKG) ->
    Interactome link prediction & calibrated scoring (IPE/BIFM) -> Content-hashed artifact.
    """
    policy_gate.validate_payload_inputs(
        "protein_to_interactome", payload, ["protein_a"]
    )
    protein_a = str(payload["protein_a"]).strip().upper()
    protein_b = str(payload.get("protein_b", "")).strip().upper() or None
    top_k = int(payload.get("top_k", 5))
    sequence_override: Optional[str] = payload.get("sequence")

    if on_progress:
        on_progress(0.2)

    # 1. Sequence resolution & PIE encoding provenance
    seq_used = sequence_override
    seq_sha = (
        hashlib.sha256(seq_used.encode("utf-8")).hexdigest()[:16] if seq_used else None
    )
    pie_source = "user_fasta_input" if seq_used else "string_v12_indexed_cache"

    if seq_used:
        from ai.protein_foundation.registry import registry

        adapter = registry.get("esm2")
        esm_out = adapter.embed(seq_used[:1022])
        pie_dim = len(esm_out["pooled"])
    else:
        pie_dim = 640

    pie_prov = provenance_tracker.record(
        pipeline_stage="M1.1_protein_sequence_encoding",
        evidence_class=EvidenceClass.INFERRED,
        inputs_summary={"protein_a": protein_a, "source": pie_source},
        dataset_refs=[STRING_DATASET_REF],
        model_refs=[
            ModelRef(
                model_id="facebook/esm2_t30_150M_UR50D",
                model_family="ESM-2",
                version="t30_150M",
                is_calibrated=False,
            )
        ],
        transformations=[f"ESM-2 mean-pooled token embedding (dim={pie_dim})"],
        output_payload={
            "protein_a": protein_a,
            "embedding_dim": pie_dim,
            "sequence_sha256": seq_sha,
        },
        persist=False,
    )

    if on_progress:
        on_progress(0.5)

    # 2. Interactome Graph Retrieval & BIFM GatedDualSAGE Prediction
    from ai.bifm import bifm_foundation_model
    from ai.interaction_prediction.calibration.scaling import calibrator

    if not bifm_foundation_model.is_live_loaded:
        raise RuntimeError(
            "BIFM/IPE trained checkpoint is unavailable; cannot execute M1 link prediction."
        )

    ckpt_hash = _file_sha256_prefix(bifm_foundation_model.checkpoint_path)
    model_ref = ModelRef(
        model_id="graphsage_string_v1",
        model_family="GatedDualSAGE",
        version="2.1.0",
        checkpoint_path=bifm_foundation_model.checkpoint_path,
        checkpoint_sha256=ckpt_hash,
        trained_dataset_id=STRING_DATASET_REF.dataset_id,
        calibration_method=calibrator.method_name,
        is_calibrated=calibrator.is_fitted,
    )

    latent_rep = bifm_foundation_model.get_protein_embedding(protein_a)
    neighbors = bifm_foundation_model.find_latent_neighbors(protein_a, top_k=top_k)

    target_partner = protein_b or (neighbors[0].protein_symbol if neighbors else "TP53")
    raw_pred = bifm_foundation_model.predict_link(protein_a, target_partner)
    calibrated_score = calibrator.calibrate(raw_pred.link_probability)

    if on_progress:
        on_progress(0.85)

    ev_list: List[EvidenceRef] = []
    if raw_pred.ground_truth_in_string:
        ev_list.append(
            EvidenceRef(
                evidence_id=f"str-phys-{protein_a}-{target_partner}",
                evidence_class=EvidenceClass.CURATED,
                source_database="STRING v12 Physical Links",
                independence_group="string_physical_v12",
                raw_score_semantics="combined_score_threshold_ge_700",
                qualification_note="Observed physical link edge in STRING v12 subgraph.",
            )
        )

    pred_prov = provenance_tracker.record(
        pipeline_stage="M1.2_interactome_link_prediction",
        evidence_class=EvidenceClass.PREDICTED,
        inputs_summary={
            "protein_a": protein_a,
            "protein_b": target_partner,
            "top_k": top_k,
        },
        dataset_refs=[STRING_DATASET_REF],
        model_refs=[model_ref],
        evidence_refs=ev_list,
        transformations=[
            "2-layer GatedDualSAGE message passing over STRING v12 physical graph",
            "Symmetrical pairwise MLP link scoring",
            f"Probability calibration ({calibrator.method_name})",
        ],
        parent_trace_ids=[pie_prov.trace_id],
        compute_device=str(bifm_foundation_model.device),
        deterministic_seed=42,
        output_payload={
            "raw_score": raw_pred.link_probability,
            "calibrated_score": calibrated_score,
        },
        persist=True,
    )

    entity_a = BiologicalEntityRef(
        entity_id=f"symbol:{protein_a}",
        entity_type="protein",
        symbol=protein_a,
        ncbi_taxid=9606,
        organism_name="Homo sapiens",
        sequence_sha256=seq_sha,
    )
    entity_b = BiologicalEntityRef(
        entity_id=f"symbol:{target_partner}",
        entity_type="protein",
        symbol=target_partner,
        ncbi_taxid=9606,
        organism_name="Homo sapiens",
    )

    pred_contract = PredictionResult(
        task="protein_interaction_prediction",
        entities=[entity_a, entity_b],
        context=BiologicalContext(
            organism_taxid=9606, condition="human_physical_interactome"
        ),
        raw_score=raw_pred.link_probability,
        calibrated_score=calibrated_score if calibrator.is_fitted else None,
        score_type=(
            "calibrated_interaction_probability"
            if calibrator.is_fitted
            else "uncalibrated_model_score"
        ),
        prediction_label=(
            "interacting" if raw_pred.is_interacting else "non_interacting"
        ),
        details={
            "ground_truth_in_string": raw_pred.ground_truth_in_string,
            "confidence_tier": raw_pred.confidence_tier,
            "interaction_type_status": "not_independently_trained",
            "latent_embedding_dim": latent_rep.dim,
            "top_latent_neighbors": [n.to_dict() for n in neighbors],
        },
        uncertainty=UncertaintyEstimate(
            calibrated=calibrator.is_fitted,
            calibration_method=calibrator.method_name if calibrator.is_fitted else None,
            ece=calibrator.last_ece,
            brier_score=calibrator.last_brier,
            epistemic_note=(
                "Calibrated via Platt/temperature scaling on held-out STRING v12 validation split."
                if calibrator.is_fitted
                else "Raw model score; temperature scaling parameter has not been fitted on held-out validation."
            ),
        ),
        evidence=ev_list,
        dataset_refs=[STRING_DATASET_REF],
        model_ref=model_ref,
        provenance=pred_prov,
    )
    policy_gate.validate_prediction(pred_contract)

    return ScientificArtifact(
        workflow_name="protein_to_interactome",
        summary=f"M1 Protein-to-Interactome completed for {protein_a} <-> {target_partner} (score={raw_pred.link_probability:.4f}).",
        payload={
            "prediction": pred_contract.model_dump(),
            "pie_encoding_trace": pie_prov.model_dump(),
            "latent_neighbors": [n.to_dict() for n in neighbors],
        },
        provenance=pred_prov,
    )


def run_pathway_enrichment_workflow(
    payload: Dict[str, Any],
    on_progress: Optional[Callable[[float], None]] = None,
) -> ScientificArtifact:
    policy_gate.validate_payload_inputs("pathway_enrichment", payload, ["genes"])
    genes: List[str] = [
        str(g).strip().upper() for g in payload["genes"] if str(g).strip()
    ]
    p_cutoff = float(payload.get("p_value_cutoff", 0.05))
    if on_progress:
        on_progress(0.4)

    from services.api.services.pathway_service import pathway_service

    results = pathway_service.run_enrichment(genes, p_cutoff=p_cutoff)
    prov = provenance_tracker.record(
        pipeline_stage="PaIE_hypergeometric_ora",
        evidence_class=EvidenceClass.INFERRED,
        inputs_summary={"genes": genes, "p_value_cutoff": p_cutoff},
        transformations=[
            "Hypergeometric Over-Representation Analysis",
            "Benjamini-Hochberg FDR adjustment",
        ],
        output_payload={"enriched_count": len(results)},
        persist=True,
    )
    return ScientificArtifact(
        workflow_name="pathway_enrichment",
        summary=f"ORA enrichment evaluated {len(genes)} genes and identified {len(results)} significant pathways.",
        payload={"genes": genes, "results": results},
        provenance=prov,
    )


def run_mapk_simulation_workflow(
    payload: Dict[str, Any],
    on_progress: Optional[Callable[[float], None]] = None,
) -> ScientificArtifact:
    duration = float(payload.get("duration", 100.0))
    ras_input = float(payload.get("ras_gtp", 0.5))
    if on_progress:
        on_progress(0.4)

    from ai.cellular_simulation.deterministic.ode_engine import DeterministicODEEngine
    from ai.cellular_simulation.model_builder.pathway_models import ModelLibrary

    engine = DeterministicODEEngine()
    model = ModelLibrary.get_model("mapk_erk_cascade")
    model.species["RasGTP"].initial_amount = ras_input
    sim_res = engine.simulate(model, duration=duration, dt=0.5, method="RK4")

    # Mass conservation audit: Raf_total = Raf + Raf_star
    raf_init = (
        model.species["Raf"].initial_amount + model.species["Raf_star"].initial_amount
    )
    raf_final = sim_res.trajectories["Raf"][-1] + sim_res.trajectories["Raf_star"][-1]
    mek_init = (
        model.species["MEK"].initial_amount + model.species["MEK_star"].initial_amount
    )
    mek_final = sim_res.trajectories["MEK"][-1] + sim_res.trajectories["MEK_star"][-1]

    conservation = {
        "raf_pool_drift": abs(raf_final - raf_init),
        "mek_pool_drift": abs(mek_final - mek_init),
        "conserved": abs(raf_final - raf_init) < 1e-4
        and abs(mek_final - mek_init) < 1e-4,
    }

    prov = provenance_tracker.record(
        pipeline_stage="CSE_deterministic_ode_simulation",
        evidence_class=EvidenceClass.SIMULATED,
        inputs_summary={
            "model_id": "mapk_erk_cascade",
            "duration": duration,
            "ras_gtp": ras_input,
        },
        transformations=[
            "RK4 ODE numerical integration",
            "Moiety mass-conservation verification",
        ],
        output_payload=conservation,
        persist=True,
    )
    return ScientificArtifact(
        workflow_name="mapk_simulation",
        summary=f"MAPK/ERK ODE simulation completed (duration={duration}s, conserved={conservation['conserved']}).",
        payload={
            "model_id": "mapk_erk_cascade",
            "time_points": sim_res.time_points,
            "trajectories": sim_res.trajectories,
            "conservation_checks": conservation,
        },
        provenance=prov,
    )


WORKFLOW_REGISTRY: Dict[str, Dict[str, Any]] = {
    "protein_to_interactome": {
        "title": "M1: Protein-to-Interactome Discovery",
        "engines": ["PIE", "UBKG", "IPE", "BIFM"],
        "runner": run_protein_to_interactome_m1,
        "required_inputs": ["protein_a"],
    },
    "pathway_enrichment": {
        "title": "M2a: Hypergeometric Pathway Enrichment (ORA)",
        "engines": ["PaIE"],
        "runner": run_pathway_enrichment_workflow,
        "required_inputs": ["genes"],
    },
    "mapk_simulation": {
        "title": "M3a: Deterministic MAPK/ERK Cascade ODE Simulation",
        "engines": ["CSE"],
        "runner": run_mapk_simulation_workflow,
        "required_inputs": [],
    },
}
