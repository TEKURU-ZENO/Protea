"""
PROTEA Programme 4 — Expanded Protein Interaction Modelling Portfolio (PIM-1 to PIM-10)
Connects sequence compatibility, domain/motif mechanisms, SAII structures,
complex assembly, gated affinity kinetics, PTM conditioning, mutant rewiring,
CAIE context conditioning, SBI dynamics, and uncertainty/OOD intelligence.
"""

from __future__ import annotations

import logging
import math
from typing import Any, Dict, List, Optional

logger = logging.getLogger("ai.protein_interaction.pim_suite")

from packages.biological_contracts import (
    ContextRecord,
    EvidenceClass,
    InteractionCategory,
    MaturityLevel,
)
from pipelines.data_foundation.registry import data_foundation
from ai.protein_intelligence.representation import pie_v2
from ai.structure_intelligence.engine import saii_engine
from ai.context_interactome.engine import caie_engine
from ai.spatiotemporal.engine import sbi_engine


class PIMPolicyViolation(ValueError):
    """Raised when an invalid kinetic or taxonomic inference is requested."""


class ProteinInteractionPortfolio:
    """Unified interface across PIM-1 through PIM-10."""

    # PIM-1: Sequence compatibility (GatedDualSAGE + PIE biochemical cosine)
    def pim1_sequence_interaction(self, protein_a: str, protein_b: str) -> Dict[str, Any]:
        sym_a, sym_b = protein_a.strip().upper(), protein_b.strip().upper()
        prof_a = pie_v2.build_multiscale_profile(sym_a)
        prof_b = pie_v2.build_multiscale_profile(sym_b)

        va = prof_a["representations"]["protein_biochemical_24d"]["vector"]
        vb = prof_b["representations"]["protein_biochemical_24d"]["vector"]
        dot = sum(x * y for x, y in zip(va, vb))
        na = math.sqrt(sum(x * x for x in va)) or 1.0
        nb = math.sqrt(sum(x * x for x in vb)) or 1.0
        biochem_sim = round(dot / (na * nb), 4)

        gnn_raw, gnn_cal, is_cal, in_string = None, None, False, False
        siam_raw, siam_cal = None, None
        gnn_error: Optional[str] = None
        try:
            from ai.bifm import bifm_foundation_model
            from ai.protein_interaction.pim1_models import pim1_siamese_inference

            if (
                bifm_foundation_model.is_live_loaded
                and sym_a in bifm_foundation_model.node_to_idx
                and sym_b in bifm_foundation_model.node_to_idx
            ):
                p = bifm_foundation_model.predict_link(sym_a, sym_b)
                gnn_raw = p.raw_probability
                gnn_cal = p.calibrated_score
                is_cal = p.is_calibrated
                in_string = p.ground_truth_in_string
                if bifm_foundation_model.X is not None and pim1_siamese_inference.ensure_loaded():
                    ea = bifm_foundation_model.X[bifm_foundation_model.node_to_idx[sym_a]].cpu()
                    eb = bifm_foundation_model.X[bifm_foundation_model.node_to_idx[sym_b]].cpu()
                    siam_raw, siam_cal = pim1_siamese_inference.predict_pair_from_embeddings(ea, eb)
        except Exception as exc:
            logger.warning("[PIM-1] BIFM link lookup failed for %s-%s: %s", sym_a, sym_b, exc)
            gnn_error = f"{type(exc).__name__}: {exc}"

        return {
            "pim_module": "PIM-1_Sequence_Compatibility",
            "protein_a": sym_a,
            "protein_b": sym_b,
            "gnn_raw_probability": gnn_raw,
            "gnn_calibrated_probability": gnn_cal,
            "siamese_esm2_raw_probability": siam_raw,
            "siamese_esm2_calibrated_probability": siam_cal,
            "is_calibrated": is_cal or (siam_cal is not None),
            "observed_in_string": in_string,
            "gnn_error": gnn_error,
            "biochemical_descriptor_cosine": biochem_sim,
            "biochemical_cosine_note": "Cosine similarity descriptor only; not a calibrated binding probability.",
            "evidence_class": EvidenceClass.CURATED.value if in_string else EvidenceClass.PREDICTED.value,
        }

    # PIM-2: Domain & motif mechanistic compatibility
    def pim2_domain_motif_compatibility(self, protein_a: str, protein_b: str) -> Dict[str, Any]:
        saii = saii_engine.evaluate_interface_compatibility(protein_a, protein_b)
        prof_a = pie_v2.build_multiscale_profile(protein_a)
        prof_b = pie_v2.build_multiscale_profile(protein_b)
        slims_a = {m["motif_id"] for m in prof_a["annotations"]["matched_slims"]}
        slims_b = {m["motif_id"] for m in prof_b["annotations"]["matched_slims"]}
        doms_a = {d["domain_name"] for d in prof_a["annotations"]["curated_domains"]}
        doms_b = {d["domain_name"] for d in prof_b["annotations"]["curated_domains"]}

        motif_links: List[str] = []
        if "LIG_SH3_PxxP" in slims_a and any("SH3" in d for d in doms_b):
            motif_links.append(f"{protein_a} PxxP SLiM -> {protein_b} SH3 domain")
        if "LIG_SH3_PxxP" in slims_b and any("SH3" in d for d in doms_a):
            motif_links.append(f"{protein_b} PxxP SLiM -> {protein_a} SH3 domain")
        if "MOD_PRO_KINASE_MAPK" in slims_b and any("Pkinase" in d or "PK_" in d for d in doms_a):
            motif_links.append(f"{protein_a} kinase domain -> {protein_b} [S/T]P substrate motif")

        category = (
            InteractionCategory.DOMAIN_MEDIATED.value
            if saii["matched_domain_interfaces"]
            else InteractionCategory.MOTIF_MEDIATED.value
            if motif_links
            else InteractionCategory.FUNCTIONAL_ASSOCIATION.value
        )
        return {
            "pim_module": "PIM-2_Domain_Motif",
            "interaction_category": category,
            "matched_domain_interfaces": saii["matched_domain_interfaces"],
            "matched_motif_mechanisms": motif_links,
            "mechanistic_plausibility": saii["interface_plausibility"],
        }

    # PIM-3: Structure-aware interaction prediction (via SAII)
    def pim3_structure_interaction(
        self, protein_a: str, protein_b: str, pdb_a: Optional[str] = None, pdb_b: Optional[str] = None
    ) -> Dict[str, Any]:
        res = saii_engine.evaluate_interface_compatibility(protein_a, protein_b, pdb_a=pdb_a, pdb_b=pdb_b)
        res["pim_module"] = "PIM-3_Structure_Interface"
        return res

    # PIM-4: Multi-protein complex assembly cohesion
    def pim4_complex_assembly(self, subunits: List[str]) -> Dict[str, Any]:
        syms = [s.strip().upper() for s in subunits if s.strip()]
        if len(syms) < 2:
            raise ValueError("Complex assembly requires at least 2 subunits.")

        pair_scores: List[float] = []
        edge_details: List[Dict[str, Any]] = []
        for i in range(len(syms)):
            for j in range(i + 1, len(syms)):
                p1 = self.pim1_sequence_interaction(syms[i], syms[j])
                sc = p1["gnn_calibrated_probability"]
                if sc is None:
                    sc = saii_engine.evaluate_interface_compatibility(syms[i], syms[j])["interface_plausibility"]
                pair_scores.append(sc)
                edge_details.append({"pair": f"{syms[i]}-{syms[j]}", "score": round(sc, 4)})

        cohesion = round(sum(pair_scores) / max(1, len(pair_scores)), 4)
        curated_matches = [
            c
            for c in data_foundation._CURATED_COMPLEXES
            if set(syms).issubset(set(c["subunits"])) or set(c["subunits"]).issubset(set(syms))
        ]
        return {
            "pim_module": "PIM-4_Complex_Assembly",
            "subunits": syms,
            "interaction_category": InteractionCategory.CO_COMPLEX_ASSOCIATION.value,
            "complex_cohesion_score": cohesion,
            "subunit_pair_scores": edge_details,
            "curated_complex_matches": curated_matches,
            "evidence_class": EvidenceClass.CURATED.value if curated_matches else EvidenceClass.INFERRED.value,
        }

    # PIM-5: Interaction affinity and kinetics (STRICTLY GATED against binary score misuse!)
    def pim5_affinity_kinetics(
        self,
        protein_a: str,
        protein_b: str,
        kon_per_M_s: Optional[float] = None,
        koff_per_s: Optional[float] = None,
        assay_source: Optional[str] = None,
        from_binary_ppi_score: bool = False,
    ) -> Dict[str, Any]:
        if from_binary_ppi_score or kon_per_M_s is None or koff_per_s is None:
            raise PIMPolicyViolation(
                "Scientific Policy Violation (PIM-5): Binding affinity K_D and k_on/k_off cannot be "
                "inferred from a binary PPI classification score. Supply quantitative experimental kon_per_M_s and koff_per_s."
            )
        if kon_per_M_s <= 0 or koff_per_s <= 0:
            raise ValueError("kon_per_M_s and koff_per_s must be strictly positive.")

        kd_molar = koff_per_s / kon_per_M_s
        r_kcal = 1.987204e-3
        temp_k = 298.15
        delta_g = r_kcal * temp_k * math.log(kd_molar)

        return {
            "pim_module": "PIM-5_Affinity_Kinetics",
            "protein_a": protein_a.strip().upper(),
            "protein_b": protein_b.strip().upper(),
            "k_on_M_inv_s_inv": kon_per_M_s,
            "k_off_s_inv": koff_per_s,
            "K_D_molar": kd_molar,
            "K_D_nM": round(kd_molar * 1e9, 4),
            "delta_G_kcal_mol": round(delta_g, 4),
            "assay_source": assay_source or "quantitative_biophysical_input",
            "evidence_class": EvidenceClass.OBSERVED.value if assay_source else EvidenceClass.INFERRED.value,
        }

    # PIM-6: PTM-conditioned interaction probability P(A <-> B | PTM)
    def pim6_ptm_conditioned(
        self, protein_a: str, protein_b: str, ptm_state: str = "phosphorylated"
    ) -> Dict[str, Any]:
        basal = caie_engine.predict_contextual_interaction(
            protein_a, protein_b, ContextRecord(ptm_state="unphosphorylated")
        )
        modified = caie_engine.predict_contextual_interaction(
            protein_a, protein_b, ContextRecord(ptm_state=ptm_state)
        )
        return {
            "pim_module": "PIM-6_PTM_Conditioned",
            "interaction_category": InteractionCategory.PTM_DEPENDENT.value,
            "ptm_state": ptm_state,
            "basal_unmodified_prob": basal["contextual_probability"],
            "ptm_conditioned_prob": modified["contextual_probability"],
            "delta_ptm": round(modified["contextual_probability"] - basal["contextual_probability"], 4),
            "evidence_class": EvidenceClass.INFERRED.value,
        }

    # PIM-7: Mutation-aware interaction rewiring delta_I = I_mutant - I_ref
    def pim7_mutation_rewiring(
        self,
        mutated_protein: str,
        wildtype_aa: str,
        position: int,
        mutant_aa: str,
        partner: str,
    ) -> Dict[str, Any]:
        sym_a = mutated_protein.strip().upper()
        sym_b = partner.strip().upper()
        ref = self.pim1_sequence_interaction(sym_a, sym_b)
        ref_score = ref["gnn_calibrated_probability"]
        comparable = ref["is_calibrated"] and ref_score is not None
        if ref_score is None:
            ref_score = 0.50

        saii_mut = saii_engine.assess_mutation_interface_impact(sym_a, wildtype_aa, position, mutant_aa)
        risk = saii_mut["interface_disruption_risk"]
        # Activating/oncogenic gain-of-function mutations in EGFR/BRAF can enhance adaptor/client recruitment
        is_known_gof = (sym_a == "BRAF" and f"{wildtype_aa}{position}{mutant_aa}".upper() == "V600E") or (
            sym_a == "EGFR" and position in (790, 858)
        )
        if is_known_gof and sym_b in ("MAP2K1", "STAT3", "ERBB3"):
            mutant_score = min(0.99, round(ref_score + 0.14 * (1.0 - ref_score), 4))
            rewiring_class = "CANDIDATE_ENHANCED_RECRUITMENT"
        else:
            mutant_score = max(0.02, round(ref_score * (1.0 - 0.55 * risk), 4))
            rewiring_class = "POTENTIAL_INTERFACE_ATTENUATION" if risk >= 0.45 else "RETAINED"

        delta_i = round(mutant_score - ref_score, 4)
        return {
            "pim_module": "PIM-7_Mutation_Rewiring",
            "interaction_category": InteractionCategory.MUTANT_INTERACTION.value,
            "variant": f"{sym_a}_{wildtype_aa}{position}{mutant_aa}",
            "partner": sym_b,
            "reference_score": round(ref_score, 4),
            "mutant_score": mutant_score,
            "delta_I": delta_i,
            "comparable_calibrated_scale": comparable,
            "rewiring_classification": rewiring_class,
            "structural_assessment": saii_mut,
            "evidence_class": EvidenceClass.PREDICTED.value,
        }

    # PIM-8: Context-dependent interaction (CAIE)
    def pim8_contextual(
        self, protein_a: str, protein_b: str, context: Optional[ContextRecord] = None
    ) -> Dict[str, Any]:
        out = caie_engine.predict_contextual_interaction(protein_a, protein_b, context)
        out["pim_module"] = "PIM-8_Context_Dependent"
        return out

    # PIM-9: Dynamic temporal interaction trajectory (SBI)
    def pim9_temporal_dynamics(
        self, proteins: List[str], timepoints: List[float], tissue: str = "Lung", treatment: Optional[str] = None
    ) -> Dict[str, Any]:
        out = sbi_engine.build_temporal_interactome_trajectory(proteins, timepoints, tissue=tissue, treatment=treatment)
        out["pim_module"] = "PIM-9_Dynamic_Interactome"
        return out

    # PIM-10: Unified interaction intelligence & uncertainty envelope
    def pim10_full_interaction_intelligence(
        self,
        protein_a: str,
        protein_b: str,
        context: Optional[ContextRecord] = None,
    ) -> Dict[str, Any]:
        sym_a, sym_b = protein_a.strip().upper(), protein_b.strip().upper()
        p1 = self.pim1_sequence_interaction(sym_a, sym_b)
        p2 = self.pim2_domain_motif_compatibility(sym_a, sym_b)
        p3 = self.pim3_structure_interaction(sym_a, sym_b)
        p8 = self.pim8_contextual(sym_a, sym_b, context)

        # Out-of-distribution status check
        in_graph_a = p1["gnn_calibrated_probability"] is not None
        ood_status = "in_domain" if in_graph_a else "out_of_distribution_unindexed"

        # Epistemic uncertainty higher when OOD or when structural & context evidence disagree
        base_prob = p1["gnn_calibrated_probability"] if in_graph_a else p3["interface_plausibility"]
        disagreement = abs(base_prob - p8["contextual_probability"])
        epistemic_unc = round(
            min(0.45, (0.04 if in_graph_a else 0.25) + 0.5 * disagreement + 0.2 * p8["context_uncertainty"]),
            4,
        )
        aleatoric_unc = round(min(0.25, p8["contextual_probability"] * (1.0 - p8["contextual_probability"])), 4)

        status_label = (
            "observed_in_curated_string"
            if p1["observed_in_string"]
            else "context_specific_hypothesis"
            if p2["matched_domain_interfaces"] or context is not None
            else "predicted_interaction"
            if in_graph_a
            else "unsupported_or_ood"
        )

        return {
            "pim_module": "PIM-10_Uncertainty_Evidence_Intelligence",
            "protein_a": sym_a,
            "protein_b": sym_b,
            "status_classification": status_label,
            "interaction_category": p2["interaction_category"],
            "raw_score": p1["gnn_raw_probability"],
            "calibrated_probability": p1["gnn_calibrated_probability"],
            "contextual_probability": p8["contextual_probability"],
            "epistemic_uncertainty": epistemic_unc,
            "aleatoric_uncertainty": aleatoric_unc,
            "ood_status": ood_status,
            "maturity_level": MaturityLevel.L2_SCIENTIFICALLY_BENCHMARKED.value if in_graph_a else MaturityLevel.L1_TECHNICALLY_VERIFIED.value,
            "mechanistic_evidence": {
                "domain_interfaces": p2["matched_domain_interfaces"],
                "motif_mechanisms": p2["matched_motif_mechanisms"],
                "structural_confidence": p3["structural_confidence"],
                "interface_plausibility": p3["interface_plausibility"],
            },
            "supporting_and_conflicting_evidence": {
                "observed_in_string": p1["observed_in_string"],
                "context_notes": p8["notes"],
            },
            "model_and_dataset_versions": {
                "gnn": "GatedDualSAGE_STRING_v1",
                "dataset": "STRING_v12_9606_2000",
                "calibration": "temperature_scaling_val_fitted",
            },
        }


pim_suite = ProteinInteractionPortfolio()
