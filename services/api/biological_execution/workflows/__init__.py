"""
BIEL Registered End-to-End Scientific Workflows (M1–M5)
Connects PIE, UBKG, IPE/BIFM, PaIE, BRE, CSE, MTIE, and MOEIE through typed contracts,
single-pass probability calibration, policy gates, and SHA-256 provenance envelopes.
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
    Protein resolution / ESM-2 sequence encoding -> GatedDualSAGE message passing ->
    Single-pass validation-fitted probability calibration -> Content-addressed artifact.
    """
    policy_gate.validate_payload_inputs(
        "protein_to_interactome", payload, ["protein_a"]
    )
    protein_a = str(payload["protein_a"]).strip().upper()
    protein_b = str(payload.get("protein_b", "")).strip().upper() or None
    top_k = int(payload.get("top_k", 5))
    sequence_override: Optional[str] = payload.get("sequence")

    from ai.bifm import bifm_foundation_model
    from ai.interaction_prediction.calibration.scaling import calibrator

    if not bifm_foundation_model.is_live_loaded or bifm_foundation_model.X is None:
        raise RuntimeError(
            "BIFM/IPE trained checkpoint is unavailable; cannot execute M1 link prediction."
        )

    if on_progress:
        on_progress(0.25)

    # 1. Sequence Feature Resolution vs Live Inductive ESM-2 Encoding (P0-02 fix)
    seq_sha = (
        hashlib.sha256(sequence_override.encode("utf-8")).hexdigest()[:16]
        if sequence_override
        else None
    )
    inductive_vec: Optional[List[float]] = None

    if sequence_override:
        from ai.protein_foundation.registry import registry

        adapter = registry.get("esm2")
        esm_out = adapter.embed(sequence_override[:1022])
        inductive_vec = esm_out["pooled"].tolist()
        pie_dim = len(inductive_vec)
        pie_prov = provenance_tracker.record(
            pipeline_stage="M1.1_live_esm2_sequence_encoding",
            evidence_class=EvidenceClass.INFERRED,
            inputs_summary={
                "protein_a": protein_a,
                "source": "live_esm2_forward_pass",
                "sequence_length": len(sequence_override),
            },
            dataset_refs=[STRING_DATASET_REF],
            model_refs=[
                ModelRef(
                    model_id="facebook/esm2_t30_150M_UR50D",
                    model_family="ESM-2",
                    version="t30_150M",
                    is_calibrated=False,
                )
            ],
            transformations=[
                f"Live ESM-2 forward pass over supplied sequence (dim={pie_dim})",
                "Inductive substitution into GatedDualSAGE node feature matrix X",
            ],
            output_payload={
                "protein_a": protein_a,
                "embedding_dim": pie_dim,
                "sequence_sha256": seq_sha,
            },
            persist=False,
        )
    else:
        if protein_a not in bifm_foundation_model.node_to_idx:
            raise ValueError(
                f"Protein '{protein_a}' is not indexed in STRING v12 graph; supply 'sequence' for inductive inference."
            )
        pie_dim = int(bifm_foundation_model.X.shape[1])
        pie_prov = provenance_tracker.record(
            pipeline_stage="M1.1_indexed_feature_lookup",
            evidence_class=EvidenceClass.CURATED,
            inputs_summary={
                "protein_a": protein_a,
                "source": "string_v12_precomputed_esm2_node_features",
            },
            dataset_refs=[STRING_DATASET_REF],
            transformations=[
                f"Resolved precomputed STRING ESM-2 node feature vector for {protein_a} (dim={pie_dim}; no runtime sequence forward pass executed)"
            ],
            output_payload={"protein_a": protein_a, "feature_dim": pie_dim},
            persist=False,
        )

    if on_progress:
        on_progress(0.55)

    # 2. Latent Neighbors & Single-Pass Calibrated GNN Prediction (P0-01 fix)
    ckpt_hash = _file_sha256_prefix(bifm_foundation_model.checkpoint_path)
    if protein_a in bifm_foundation_model.node_to_idx:
        latent_rep = bifm_foundation_model.get_protein_embedding(protein_a)
        neighbors = bifm_foundation_model.find_latent_neighbors(protein_a, top_k=top_k)
        latent_dim = latent_rep.dim
    else:
        neighbors = []
        latent_dim = 64

    if protein_b:
        target_partner = protein_b
        partner_selection_mode = "explicit_partner"
    elif neighbors:
        target_partner = neighbors[0].protein_symbol
        partner_selection_mode = "top_indexed_latent_neighbor"
    else:
        raise ValueError(
            f"Explicit 'protein_b' is required when focal protein '{protein_a}' has no indexed "
            "interactome neighbors; PROTEA prohibits silent target substitution."
        )

    if inductive_vec is not None:
        pred_out = bifm_foundation_model.predict_link_inductive(
            protein_a, target_partner, inductive_vec
        )
    else:
        pred_out = bifm_foundation_model.predict_link(protein_a, target_partner)

    # Read single-pass raw vs calibrated values cleanly (NEVER double calibrate)
    raw_prob = float(pred_out.raw_probability)
    calibrated_score = pred_out.calibrated_score
    is_cal = bool(pred_out.is_calibrated and calibrated_score is not None)

    if on_progress:
        on_progress(0.85)

    ev_list: List[EvidenceRef] = []
    if pred_out.ground_truth_in_string:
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

    model_ref = ModelRef(
        model_id="graphsage_string_v1",
        model_family="GatedDualSAGE",
        version="2.1.0",
        checkpoint_path=bifm_foundation_model.checkpoint_path,
        checkpoint_sha256=ckpt_hash,
        trained_dataset_id=STRING_DATASET_REF.dataset_id,
        calibration_method=pred_out.calibration_method,
        is_calibrated=is_cal,
    )

    pred_prov = provenance_tracker.record(
        pipeline_stage="M1.2_interactome_link_prediction",
        evidence_class=EvidenceClass.PREDICTED,
        inputs_summary={
            "protein_a": protein_a,
            "protein_b": target_partner,
            "partner_selection_mode": partner_selection_mode,
            "top_k": top_k,
            "inductive_sequence_supplied": sequence_override is not None,
        },
        dataset_refs=[STRING_DATASET_REF],
        model_refs=[model_ref],
        evidence_refs=ev_list,
        transformations=[
            "2-layer GatedDualSAGE message passing over STRING v12 physical graph",
            "Symmetrical pairwise MLP link scoring",
            f"Single-pass probability calibration ({pred_out.calibration_method or 'uncalibrated'})",
        ],
        parent_trace_ids=[pie_prov.trace_id],
        compute_device=str(bifm_foundation_model.device),
        deterministic_seed=42,
        output_payload={
            "raw_logit": pred_out.raw_logit,
            "raw_probability": raw_prob,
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
        raw_score=raw_prob,
        calibrated_score=calibrated_score if is_cal else None,
        score_type=pred_out.score_type,
        prediction_label=(
            "interacting" if pred_out.is_interacting else "non_interacting"
        ),
        details={
            "raw_logit": pred_out.raw_logit,
            "partner_selection_mode": partner_selection_mode,
            "ground_truth_in_string": pred_out.ground_truth_in_string,
            "confidence_tier": pred_out.confidence_tier,
            "interaction_type_status": "not_independently_trained",
            "latent_embedding_dim": latent_dim,
            "inductive_sequence_used": sequence_override is not None,
            "top_latent_neighbors": [n.to_dict() for n in neighbors],
        },
        uncertainty=UncertaintyEstimate(
            calibrated=is_cal,
            calibration_method=pred_out.calibration_method if is_cal else None,
            ece=calibrator.last_ece if is_cal else None,
            brier_score=calibrator.last_brier if is_cal else None,
            epistemic_note=(
                "Single-pass temperature scaling fitted strictly on held-out STRING v12 validation split."
                if is_cal
                else "Uncalibrated raw model sigmoid score."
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
        summary=(
            f"M1 Protein-to-Interactome completed for {protein_a} <-> {target_partner} "
            f"(raw={raw_prob:.4f}, calibrated={calibrated_score if is_cal else 'N/A'})."
        ),
        payload={
            "prediction": pred_contract.model_dump(),
            "feature_trace": pie_prov.model_dump(),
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
        pipeline_stage="M2a_hypergeometric_ora",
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


def run_interactome_to_mechanism_m2(
    payload: Dict[str, Any],
    on_progress: Optional[Callable[[float], None]] = None,
) -> ScientificArtifact:
    """
    Milestone M2 End-to-End Workflow:
    BIFM Interactome Neighborhood -> PaIE Pathway Enrichment -> BRE Causal & Hypothesis Reasoning.
    """
    policy_gate.validate_payload_inputs(
        "interactome_to_mechanism", payload, ["focal_protein"]
    )
    focal = str(payload["focal_protein"]).strip().upper()
    query = str(
        payload.get(
            "question",
            f"Why is {focal} signaling altered across its local interactome neighborhood?",
        )
    )
    top_k = int(payload.get("top_k", 8))

    from ai.bifm import bifm_foundation_model
    from services.api.services.biological_reasoning_service import (
        biological_reasoning_service,
    )
    from services.api.services.pathway_service import pathway_service

    if on_progress:
        on_progress(0.25)

    neighbors = bifm_foundation_model.find_latent_neighbors(focal, top_k=top_k)
    gene_set = [focal] + [n.protein_symbol for n in neighbors]

    if on_progress:
        on_progress(0.55)

    enriched = pathway_service.run_enrichment(gene_set, p_cutoff=0.25)

    if on_progress:
        on_progress(0.8)

    reasoning_report = biological_reasoning_service.execute_reasoning_query(query)
    report_dict = reasoning_report.model_dump()

    prov = provenance_tracker.record(
        pipeline_stage="M2_interactome_pathway_mechanism",
        evidence_class=EvidenceClass.INFERRED,
        inputs_summary={"focal_protein": focal, "top_k": top_k, "question": query},
        dataset_refs=[STRING_DATASET_REF],
        transformations=[
            "GatedDualSAGE latent neighbor retrieval",
            "PaIE hypergeometric pathway enrichment",
            "BRE mechanistic chain reconstruction & hypothesis ranking",
        ],
        output_payload={
            "neighbor_count": len(neighbors),
            "enriched_pathway_count": len(enriched),
            "hypotheses_count": len(report_dict.get("competing_hypotheses", [])),
        },
        persist=True,
    )
    return ScientificArtifact(
        workflow_name="interactome_to_mechanism",
        summary=f"M2 Interactome->Pathway->Mechanism completed for {focal} ({len(enriched)} pathways, {len(report_dict.get('competing_hypotheses', []))} hypotheses).",
        payload={
            "focal_protein": focal,
            "neighborhood_genes": gene_set,
            "enriched_pathways": enriched,
            "reasoning_report": report_dict,
        },
        provenance=prov,
    )


def run_mapk_simulation_workflow(
    payload: Dict[str, Any],
    on_progress: Optional[Callable[[float], None]] = None,
) -> ScientificArtifact:
    """
    Milestone M3 End-to-End Workflow (P0-04 fixed):
    Uses verified ModelFactory.create_mapk_cascade_model() + DeterministicODEEngine + conservation audit.
    """
    duration = float(payload.get("duration", 100.0))
    ras_input = float(payload.get("ras_gtp", 0.5))
    if on_progress:
        on_progress(0.4)

    from ai.cellular_simulation.deterministic.ode_engine import ODEDynamicsEngine
    from ai.cellular_simulation.model_builder.model_factory import ModelFactory

    model = ModelFactory.create_mapk_cascade_model()
    model.species["RasGTP"].initial_amount = ras_input
    engine = ODEDynamicsEngine(model)
    sim_res = engine.simulate(t_span=(0.0, duration), dt=0.5, solver="RK4")
    trajectories = sim_res.trajectory.species_trajectories

    raf_init = (
        model.species["Raf"].initial_amount + model.species["Raf_star"].initial_amount
    )
    raf_final = trajectories["Raf"][-1] + trajectories["Raf_star"][-1]
    mek_init = (
        model.species["MEK"].initial_amount + model.species["MEK_star"].initial_amount
    )
    mek_final = trajectories["MEK"][-1] + trajectories["MEK_star"][-1]
    erk_init = (
        model.species["ERK"].initial_amount + model.species["ERK_star"].initial_amount
    )
    erk_final = trajectories["ERK"][-1] + trajectories["ERK_star"][-1]

    conservation = {
        "raf_pool_drift": abs(raf_final - raf_init),
        "mek_pool_drift": abs(mek_final - mek_init),
        "erk_pool_drift": abs(erk_final - erk_init),
        "conserved": (
            abs(raf_final - raf_init) < 1e-4
            and abs(mek_final - mek_init) < 1e-4
            and abs(erk_final - erk_init) < 1e-4
        ),
    }

    prov = provenance_tracker.record(
        pipeline_stage="M3_cse_deterministic_ode_simulation",
        evidence_class=EvidenceClass.SIMULATED,
        inputs_summary={
            "model_id": "mapk_erk_cascade",
            "duration": duration,
            "ras_gtp": ras_input,
        },
        transformations=[
            "ModelFactory.create_mapk_cascade_model instantiation",
            "RK4 ODE numerical integration",
            "Moiety mass-conservation verification across Raf/MEK/ERK tiers",
        ],
        output_payload=conservation,
        persist=True,
    )
    return ScientificArtifact(
        workflow_name="mapk_simulation",
        summary=f"M3 MAPK/ERK ODE simulation completed (duration={duration}s, conserved={conservation['conserved']}).",
        payload={
            "model_id": "mapk_erk_cascade",
            "time_points": sim_res.trajectory.times,
            "trajectories": trajectories,
            "conservation_checks": conservation,
        },
        provenance=prov,
    )


def run_mutation_to_therapeutic_m4(
    payload: Dict[str, Any],
    on_progress: Optional[Callable[[float], None]] = None,
) -> ScientificArtifact:
    """
    Milestone M4 End-to-End Workflow:
    MTIE variant effect prediction -> interaction rewiring -> disease mechanism -> target prioritization.
    """
    policy_gate.validate_payload_inputs(
        "mutation_to_therapeutic",
        payload,
        ["gene_symbol", "wildtype_aa", "position", "mutant_aa"],
    )
    gene = str(payload["gene_symbol"]).strip().upper()
    wt = str(payload["wildtype_aa"]).strip().upper()
    pos = int(payload["position"])
    mut = str(payload["mutant_aa"]).strip().upper()
    disease = str(payload.get("disease_context", "Melanoma"))

    from services.api.services.mutation_therapeutics_service import (
        MutationTherapeuticsService,
    )

    mutation_therapeutics_service = MutationTherapeuticsService()

    if on_progress:
        on_progress(0.3)

    effect = mutation_therapeutics_service.predict_mutation_effect(gene, wt, pos, mut)
    rewiring = mutation_therapeutics_service.predict_rewiring(
        gene,
        wt,
        pos,
        mut,
        functional_class=effect.get("functional_class", "gain_of_function"),
    )

    if on_progress:
        on_progress(0.75)

    targets = mutation_therapeutics_service.discover_targets(mutant_gene=gene)

    prov = provenance_tracker.record(
        pipeline_stage="M4_mutation_to_therapeutic_hypothesis",
        evidence_class=EvidenceClass.PREDICTED,
        inputs_summary={
            "variant": f"{gene}_{wt}{pos}{mut}",
            "disease_context": disease,
        },
        transformations=[
            "Ensemble mutation functional impact prediction",
            "Reference-vs-mutant interactome rewiring prediction",
            "Multi-criteria therapeutic target prioritization",
        ],
        output_payload={
            "functional_class": effect.get("functional_class"),
            "candidate_targets_count": len(targets),
        },
        persist=True,
    )
    return ScientificArtifact(
        workflow_name="mutation_to_therapeutic",
        summary=(
            f"M4 Variant-to-Therapeutic hypothesis generated for {gene} {wt}{pos}{mut} "
            f"(class={effect.get('functional_class')}, computational hypothesis only)."
        ),
        payload={
            "variant": f"{gene}_{wt}{pos}{mut}",
            "mutation_effect": effect,
            "interaction_rewiring": rewiring,
            "target_prioritization": targets,
            "clinical_disclaimer": "In-silico translational hypothesis; requires experimental validation before therapeutic relevance.",
        },
        provenance=prov,
    )


def run_multiomics_to_evolution_m5(
    payload: Dict[str, Any],
    on_progress: Optional[Callable[[float], None]] = None,
) -> ScientificArtifact:
    """
    Milestone M5 End-to-End Workflow:
    MOEIE residue conservation -> Bayesian coverage uncertainty -> cross-species PPI transfer.
    """
    policy_gate.validate_payload_inputs(
        "multiomics_to_evolution", payload, ["gene_symbol"]
    )
    gene = str(payload["gene_symbol"]).strip().upper()
    partner = str(payload.get("partner_symbol", "MAP2K1")).strip().upper()
    pos = int(payload.get("position", 600))
    target_taxid = int(payload.get("target_taxid", 10090))

    from services.api.services.moeie_service import MOEIEService

    moeie_service = MOEIEService()

    if on_progress:
        on_progress(0.35)

    conservation = moeie_service.evaluate_conservation(gene, pos)
    coverage = moeie_service.evaluate_coverage_uncertainty(
        f"{gene}-{partner}", observed=[9606], unobserved=[target_taxid]
    )

    if on_progress:
        on_progress(0.75)

    transfer = moeie_service.predict_evolutionary_ppi_transfer(
        gene, partner, source_taxid=9606, target_taxid=target_taxid
    )

    prov = provenance_tracker.record(
        pipeline_stage="M5_multiomics_evolutionary_discovery",
        evidence_class=EvidenceClass.INFERRED,
        inputs_summary={
            "gene_symbol": gene,
            "partner_symbol": partner,
            "position": pos,
            "target_taxid": target_taxid,
        },
        transformations=[
            "Comparative residue conservation and gene constraint lookup",
            "Empirical Bayesian coverage-aware divergence uncertainty estimation",
            "Evolution-informed cross-species PPI transfer prediction",
        ],
        output_payload={
            "conserved_score": conservation.get("residue_conservation", {}).get(
                "conservation_score"
            ),
            "transfer_probability": transfer.get("transfer_probability"),
        },
        persist=True,
    )
    return ScientificArtifact(
        workflow_name="multiomics_to_evolution",
        summary=f"M5 Evolutionary transfer analysis completed for {gene}-{partner} (target_taxid={target_taxid}).",
        payload={
            "conservation": conservation,
            "coverage_uncertainty": coverage,
            "cross_species_transfer": transfer,
        },
        provenance=prov,
    )


def run_flagship_discovery_workflow(
    payload: Dict[str, Any],
    on_progress: Optional[Callable[[float], None]] = None,
) -> ScientificArtifact:
    """
    Master Flagship Workflow (Section 1 & Programmes 1-13):
    Integrates Data Foundation 2.0 -> UBKG 2.0 -> PIE 2.0 -> SAII -> CAIE -> PIM-1..10 ->
    MTIE 2.0 -> CPIE -> CSE 2.0 -> EDALE via ABDE 2.0 synthesizer.
    """
    from ai.ai_scientist.abde_v2 import abde_v2

    if on_progress:
        on_progress(0.2)

    protein = str(payload.get("protein_symbol", "EGFR")).strip().upper()
    partner = str(payload.get("partner_symbol", "GRB2")).strip().upper()
    wt = str(payload.get("wildtype_aa", "T")).strip().upper()
    pos = int(payload.get("position", 790))
    mut = str(payload.get("mutant_aa", "M")).strip().upper()
    tissue = str(payload.get("tissue", "Lung"))
    cell_type = str(payload.get("cell_type", "epithelial"))
    treatment = str(payload.get("treatment", "Osimertinib"))

    report = abde_v2.investigate_flagship_question(
        protein_symbol=protein,
        partner_symbol=partner,
        wildtype_aa=wt,
        position=pos,
        mutant_aa=mut,
        tissue=tissue,
        cell_type=cell_type,
        treatment=treatment,
        sequence_override=payload.get("sequence"),
    )

    if on_progress:
        on_progress(0.85)

    prov = provenance_tracker.record(
        pipeline_stage="MASTER_FLAGSHIP_BIOLOGICAL_INVESTIGATION",
        evidence_class=EvidenceClass.INFERRED,
        inputs_summary={
            "protein": protein,
            "partner": partner,
            "variant": f"{wt}{pos}{mut}",
            "tissue": tissue,
            "cell_type": cell_type,
            "treatment": treatment,
        },
        dataset_refs=[STRING_DATASET_REF],
        transformations=[
            "Data Foundation 2.0 & PIE 2.0 multi-scale resolution",
            "SAII structural interface & mutation perturbation analysis",
            "CAIE context-conditioned interaction scoring + PIM-1..10 uncertainty",
            "CPIE Pearl do-calculus causal perturbation + CSE 2.0 ODE cross-check",
            "EDALE Bayesian Expected Information Gain experiment selection",
        ],
        output_payload={
            "hypotheses_count": len(report["competing_hypotheses"]),
            "top_experiment": (
                report["proposed_discriminating_experiments"].get(
                    "recommended_experiment"
                )
                or {}
            ).get("experiment_id"),
        },
        persist=True,
    )
    return ScientificArtifact(
        workflow_name="flagship_discovery",
        summary=f"Flagship investigation completed for {protein} {wt}{pos}{mut} in {tissue} ({cell_type}) under {treatment}.",
        payload=report,
        provenance=prov,
    )


def run_caie_contextual_workflow(
    payload: Dict[str, Any],
    on_progress: Optional[Callable[[float], None]] = None,
) -> ScientificArtifact:
    policy_gate.validate_payload_inputs(
        "caie_contextual_ppi", payload, ["protein_a", "protein_b"]
    )
    from packages.biological_contracts import ContextRecord
    from ai.context_interactome.engine import caie_engine

    ctx = ContextRecord(**payload.get("context", {}))
    res = caie_engine.predict_contextual_interaction(
        payload["protein_a"], payload["protein_b"], ctx
    )
    prov = provenance_tracker.record(
        pipeline_stage="CAIE_contextual_interactome",
        evidence_class=EvidenceClass.INFERRED,
        inputs_summary={
            "protein_a": payload["protein_a"],
            "protein_b": payload["protein_b"],
        },
        transformations=[
            "Context-conditioned interaction probability P(I | S_i, S_j, C)"
        ],
        output_payload={"contextual_probability": res["contextual_probability"]},
        persist=True,
    )
    return ScientificArtifact(
        workflow_name="caie_contextual_ppi",
        summary=f"CAIE contextual prediction: {res['protein_a']}-{res['protein_b']} = {res['contextual_probability']}",
        payload=res,
        provenance=prov,
    )


def run_cpie_causal_workflow(
    payload: Dict[str, Any],
    on_progress: Optional[Callable[[float], None]] = None,
) -> ScientificArtifact:
    policy_gate.validate_payload_inputs(
        "cpie_causal_perturbation", payload, ["target_protein"]
    )
    from ai.causal_perturbation.engine import cpie_engine

    res = cpie_engine.simulate_do_intervention(
        payload["target_protein"],
        intervention_type=payload.get("intervention_type", "inhibition"),
        magnitude=float(payload.get("magnitude", 0.85)),
    )
    prov = provenance_tracker.record(
        pipeline_stage="CPIE_pearl_do_calculus",
        evidence_class=EvidenceClass.INFERRED,
        inputs_summary={"target_protein": payload["target_protein"]},
        transformations=[
            "SCM graph surgery do(X = x) + counterfactual delta propagation"
        ],
        output_payload={"downstream_count": len(res["downstream_effects"])},
        persist=True,
    )
    return ScientificArtifact(
        workflow_name="cpie_causal_perturbation",
        summary=f"CPIE do-intervention completed for {res['target_protein']} ({len(res['downstream_effects'])} downstream targets).",
        payload=res,
        provenance=prov,
    )


def run_edale_design_workflow(
    payload: Dict[str, Any],
    on_progress: Optional[Callable[[float], None]] = None,
) -> ScientificArtifact:
    from ai.experimental_design.engine import edale_engine

    hyps = payload.get("hypotheses") or [
        {"hypothesis_id": "H0", "prior_probability": 0.4},
        {"hypothesis_id": "H1", "prior_probability": 0.4},
        {"hypothesis_id": "H2", "prior_probability": 0.2},
    ]
    res = edale_engine.rank_experiments(
        hyps, cost_weight_lambda=float(payload.get("cost_weight_lambda", 0.08))
    )
    prov = provenance_tracker.record(
        pipeline_stage="EDALE_bayesian_active_learning",
        evidence_class=EvidenceClass.INFERRED,
        inputs_summary={"hypotheses_count": len(hyps)},
        transformations=[
            "Shannon mutual information EIG(e) - lambda * Cost(e) ranking"
        ],
        output_payload={
            "recommended": (res.get("recommended_experiment") or {}).get(
                "experiment_id"
            )
        },
        persist=True,
    )
    return ScientificArtifact(
        workflow_name="edale_experiment_design",
        summary=f"EDALE selected {(res.get('recommended_experiment') or {}).get('experiment_id')} for maximum information gain.",
        payload=res,
        provenance=prov,
    )


def run_structure_to_mechanism_workflow(
    payload: Dict[str, Any], on_progress: Optional[Callable[[float], None]] = None
) -> ScientificArtifact:
    """Workflow B: Structure -> Interface Geometry (SAII) -> Mechanism."""
    from ai.structure_intelligence.engine import saii_engine
    from ai.protein_interaction.pim_suite import pim_suite

    pa = str(payload.get("protein_a", "")).strip().upper()
    pb = str(payload.get("protein_b", "")).strip().upper()
    if not pa or not pb:
        raise ValueError(
            "Workflow 'structure_to_mechanism' requires 'protein_a' and 'protein_b'."
        )
    if on_progress:
        on_progress(0.4)
    saii = saii_engine.evaluate_interface_compatibility(
        pa,
        pb,
        pdb_a=payload.get("pdb_a"),
        pdb_b=payload.get("pdb_b"),
        complex_pdb=payload.get("complex_pdb"),
    )
    pim2 = pim_suite.pim2_domain_motif_compatibility(pa, pb)
    res = {"structural_interface": saii, "domain_motif_compatibility": pim2}
    prov = provenance_tracker.record(
        pipeline_stage="Workflow_B_structure_to_mechanism",
        evidence_class=EvidenceClass.INFERRED,
        inputs_summary={"protein_a": pa, "protein_b": pb},
        transformations=[
            "SAII 3D coordinate geometry & Pfam/SLiM mechanism evaluation"
        ],
        output_payload={"interface_plausibility": saii["interface_plausibility"]},
        persist=True,
    )
    return ScientificArtifact(
        workflow_name="structure_to_mechanism",
        summary=f"SAII evaluated structural interface plausibility {saii['interface_plausibility']} for {pa}-{pb}.",
        payload=res,
        provenance=prov,
    )


def run_context_to_dynamic_interactome_workflow(
    payload: Dict[str, Any], on_progress: Optional[Callable[[float], None]] = None
) -> ScientificArtifact:
    """Workflow D: Tissue/Cell Context -> Dynamic Spatiotemporal Interactome G_t."""
    from ai.spatiotemporal.engine import sbi_engine

    proteins = payload.get("proteins") or ["EGFR", "GRB2", "ERBB3", "AKT1"]
    tps = payload.get("timepoints_hours") or [0.0, 2.0, 12.0, 24.0]
    tissue = str(payload.get("tissue", "Lung"))
    treatment = payload.get("treatment")
    if on_progress:
        on_progress(0.5)
    traj = sbi_engine.build_temporal_interactome_trajectory(
        proteins, tps, tissue=tissue, treatment=treatment
    )
    prov = provenance_tracker.record(
        pipeline_stage="Workflow_D_context_to_dynamic_interactome",
        evidence_class=EvidenceClass.INFERRED,
        inputs_summary={"proteins": proteins, "tissue": tissue, "treatment": treatment},
        transformations=["CAIE context conditioning + SBI temporal trajectory G_t"],
        output_payload={"snapshots": len(traj["snapshots"])},
        persist=True,
    )
    return ScientificArtifact(
        workflow_name="context_to_dynamic_interactome",
        summary=f"Generated {len(traj['snapshots'])} dynamic interactome snapshots in {tissue}.",
        payload=traj,
        provenance=prov,
    )


WORKFLOW_REGISTRY: Dict[str, Dict[str, Any]] = {
    "protein_to_interactome": {
        "title": "Workflow A / M1: Protein -> Interactome Discovery",
        "engines": ["PIE", "UBKG", "IPE", "BIFM"],
        "runner": run_protein_to_interactome_m1,
        "required_inputs": ["protein_a"],
    },
    "structure_to_mechanism": {
        "title": "Workflow B: Structure -> Interaction Mechanism",
        "engines": ["SAII", "PIM2"],
        "runner": run_structure_to_mechanism_workflow,
        "required_inputs": ["protein_a", "protein_b"],
    },
    "pathway_enrichment": {
        "title": "M2a: Hypergeometric Pathway Enrichment (ORA)",
        "engines": ["PaIE"],
        "runner": run_pathway_enrichment_workflow,
        "required_inputs": ["genes"],
    },
    "interactome_to_mechanism": {
        "title": "M2: Interactome -> Pathway -> Mechanism",
        "engines": ["BIFM", "PaIE", "BRE"],
        "runner": run_interactome_to_mechanism_m2,
        "required_inputs": ["focal_protein"],
    },
    "mapk_simulation": {
        "title": "M3: Deterministic MAPK/ERK Cascade ODE Simulation",
        "engines": ["CSE"],
        "runner": run_mapk_simulation_workflow,
        "required_inputs": [],
    },
    "mutation_to_therapeutic": {
        "title": "Workflow C / M4: Mutation -> Interaction Rewiring -> Therapeutic Hypothesis",
        "engines": ["MTIE"],
        "runner": run_mutation_to_therapeutic_m4,
        "required_inputs": ["gene_symbol", "wildtype_aa", "position", "mutant_aa"],
    },
    "mutation_to_interaction_rewiring": {
        "title": "Workflow C: Mutation -> Interaction Rewiring",
        "engines": ["MTIE"],
        "runner": run_mutation_to_therapeutic_m4,
        "required_inputs": ["gene_symbol", "wildtype_aa", "position", "mutant_aa"],
    },
    "multiomics_to_evolution": {
        "title": "M5: Multi-Omics -> Evolution -> Cross-Species Discovery",
        "engines": ["MOEIE"],
        "runner": run_multiomics_to_evolution_m5,
        "required_inputs": ["gene_symbol"],
    },
    "context_to_dynamic_interactome": {
        "title": "Workflow D: Context -> Dynamic Spatiotemporal Interactome",
        "engines": ["CAIE", "SBI"],
        "runner": run_context_to_dynamic_interactome_workflow,
        "required_inputs": [],
    },
    "perturbation_to_mechanism": {
        "title": "Workflow E: Perturbation -> Causal Mechanism",
        "engines": ["CPIE", "UBKG2"],
        "runner": run_cpie_causal_workflow,
        "required_inputs": ["target_protein"],
    },
    "hypothesis_to_experiment": {
        "title": "Workflow F: Hypothesis -> Experiment Selection (Human-Gated)",
        "engines": ["EDALE"],
        "runner": run_edale_design_workflow,
        "required_inputs": [],
    },
    "flagship_discovery": {
        "title": "Master Flagship: Protein -> Structure -> Context -> Causality -> Simulation -> EDALE",
        "engines": [
            "DataFoundation2",
            "UBKG2",
            "PIE2",
            "SAII",
            "CAIE",
            "PIM10",
            "CPIE",
            "CSE2",
            "MTIE2",
            "EDALE",
            "ABDE2",
        ],
        "runner": run_flagship_discovery_workflow,
        "required_inputs": [],
    },
    "caie_contextual_ppi": {
        "title": "C1: Context-Aware Interactome Prediction P(I | S_i, S_j, C)",
        "engines": ["CAIE", "BIFM"],
        "runner": run_caie_contextual_workflow,
        "required_inputs": ["protein_a", "protein_b"],
    },
    "cpie_causal_perturbation": {
        "title": "C3: Causal Perturbation do-Calculus Intervention",
        "engines": ["CPIE", "UBKG2"],
        "runner": run_cpie_causal_workflow,
        "required_inputs": ["target_protein"],
    },
    "edale_experiment_design": {
        "title": "C5: Experimental Design & Active Learning EIG Selection",
        "engines": ["EDALE"],
        "runner": run_edale_design_workflow,
        "required_inputs": [],
    },
}
