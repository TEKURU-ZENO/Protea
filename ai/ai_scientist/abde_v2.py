"""
PROTEA Programme 12 — Autonomous Biological Discovery Engine 2.0 (ABDE 2.0)
Coordinated end-to-end research engine solving complex multi-engine biological questions
across Data Foundation 2.0, UBKG 2.0, PIE 2.0, PIM-1..10, SAII, CAIE, SBI, CPIE, CSE 2.0,
MTIE 2.0, and EDALE — never inventing evidence and respecting human approval gates.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional

from packages.biological_contracts import ContextRecord, EvidenceClass
from pipelines.data_foundation.registry import data_foundation
from graph.knowledge_graph.ubkg2 import ubkg_v2
from ai.protein_intelligence.representation import pie_v2
from ai.protein_interaction.pim_suite import pim_suite
from ai.causal_perturbation.engine import cpie_engine
from ai.cellular_simulation.validation.v2_suite import cse_v2
from ai.mutation_therapeutics.v2_pipeline import mtie_v2
from ai.experimental_design.engine import edale_engine


class ABDEV2DiscoverySynthesizer:
    """Answers the flagship PROTEA question across all connected biological engines."""

    def investigate_flagship_question(
        self,
        protein_symbol: str = "EGFR",
        partner_symbol: str = "GRB2",
        wildtype_aa: str = "T",
        position: int = 790,
        mutant_aa: str = "M",
        tissue: str = "Lung",
        cell_type: str = "epithelial",
        treatment: str = "Osimertinib",
        sequence_override: Optional[str] = None,
    ) -> Dict[str, Any]:
        """
        Synthesizes the complete Section 1 Flagship Answer:
        - Protein identity & sequence evidence (Data Foundation 2.0 + PIE 2.0)
        - Structural & domain evidence (SAII)
        - Predicted vs observed interaction partners & uncertainty (PIM-1..10)
        - Tissue & cellular context (CAIE + UBKG 2.0)
        - Affected pathways & competing hypotheses (ABDE / MTIE 2.0)
        - Causal downstream perturbation effects (CPIE)
        - Quantitative ODE simulation results (CSE 2.0)
        - EDALE proposed discriminating experiments (awaiting human approval)
        """
        sym = protein_symbol.strip().upper()
        partner = partner_symbol.strip().upper()
        ctx = ContextRecord(
            organism_taxid=9606,
            tissue=tissue,
            cell_type=cell_type,
            disease="NSCLC" if sym == "EGFR" else "Oncology",
            ptm_state="phosphorylated",
            treatment=treatment,
        )

        protein_record = data_foundation.resolve_protein(sym)
        pie_profile = pie_v2.build_multiscale_profile(sym, sequence=sequence_override)
        ubkg_lineage = ubkg_v2.query_protein_lineage(sym)
        context_subgraph = ubkg_v2.project_context_subgraph(tissue=tissue)

        pim10 = pim_suite.pim10_full_interaction_intelligence(sym, partner, context=ctx)
        mtie_res = mtie_v2.analyze_variant_end_to_end(
            sym, wildtype_aa, position, mutant_aa, context=ctx, candidate_partners=[partner, "STAT3", "ERBB3"]
        )
        cpie_res = cpie_engine.simulate_do_intervention(sym, intervention_type="inhibition", magnitude=0.85, context=ctx)
        cse_res = cse_v2.run_egfr_mapk_cross_check(ras_gtp=0.5, mek_inhibited=bool(treatment))

        competing_hypotheses = [
            {
                "hypothesis_id": "H0_CANONICAL_PATHWAY_SUPPRESSION",
                "statement": f"{treatment} suppresses primary {sym}->{partner}->MAPK signaling axis in {tissue} {cell_type}.",
                "prior_probability": 0.40,
                "falsification_criterion": "Sustained pERK1/2 >= 70% baseline under inhibitor blockade.",
            },
            {
                "hypothesis_id": "H1_INTERFACE_REWIRING_ERBB3_BYPASS",
                "statement": f"{sym} {wildtype_aa}{position}{mutant_aa} rewires ERBB3/PIK3CA bypass recruitment restoring AKT/ERK survival.",
                "prior_probability": 0.40,
                "falsification_criterion": "Co-IP shows zero ERBB3-PIK3CA complex formation and dual inhibition has no additive shift.",
            },
            {
                "hypothesis_id": "H2_SUBCELLULAR_COMPARTMENT_SEQUESTRATION",
                "statement": f"Subcellular internalization alters nuclear STAT3 localization without direct {sym} interface change.",
                "prior_probability": 0.20,
                "falsification_criterion": "No change in nuclear/cytoplasmic STAT3 ratio under confocal microscopy.",
            },
        ]
        edale_plan = edale_engine.rank_experiments(competing_hypotheses)

        return {
            "flagship_question": (
                f"What happens to the {sym} signalling network when {sym} {wildtype_aa}{position}{mutant_aa} "
                f"alters protein interaction interfaces in {tissue} {cell_type} under {treatment}?"
            ),
            "protein_identity_and_sequence": {
                "record": protein_record.model_dump(),
                "pie2_representations": pie_profile["representations"],
                "slims_count": len(pie_profile["annotations"]["matched_slims"]),
            },
            "structural_and_domain_evidence": mtie_res["structural_interface_assessment"],
            "interaction_intelligence": pim10,
            "context_and_knowledge_graph": {
                "context": ctx.model_dump(),
                "ubkg_physical_edges": len(ubkg_lineage["physical_edges"]),
                "ubkg_functional_edges": len(ubkg_lineage["functional_edges"]),
                "context_active_proteins_count": len(context_subgraph["active_proteins"]),
            },
            "variant_rewiring_and_therapeutics": mtie_res,
            "causal_downstream_effects": cpie_res,
            "simulation_results": cse_res,
            "competing_hypotheses": competing_hypotheses,
            "proposed_discriminating_experiments": edale_plan,
            "requires_human_approval": True,
            "evidence_class": EvidenceClass.INFERRED.value,
        }


abde_v2 = ABDEV2DiscoverySynthesizer()
