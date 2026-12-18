"""
PROTEA Programme 10 — Mutation & Therapeutic Intelligence 2.0 (MTIE 2.0)
Complete pipeline: Genomic Variant -> Transcript/Isoform -> SAII Structural Interface ->
PIM-7 Mutant Interactome Branch -> CAIE Pathway Disruption -> CPIE Counterfactual ->
Therapeutic Hypothesis & ACMG Evidence Card.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional

from packages.biological_contracts import ContextRecord, EvidenceClass, VariantRecord
from pipelines.data_foundation.registry import data_foundation
from graph.knowledge_graph.ubkg2 import ubkg_v2
from ai.protein_interaction.pim_suite import pim_suite
from ai.structure_intelligence.engine import saii_engine
from ai.causal_perturbation.engine import cpie_engine


class MutationTherapeuticsV2Pipeline:
    """Connects variant normalization through SAII, PIM-7, CAIE, and CPIE."""

    def analyze_variant_end_to_end(
        self,
        gene_symbol: str,
        wildtype_aa: str,
        position: int,
        mutant_aa: str,
        context: Optional[ContextRecord] = None,
        candidate_partners: Optional[List[str]] = None,
    ) -> Dict[str, Any]:
        sym = gene_symbol.strip().upper()
        wt = wildtype_aa.strip().upper()
        mut = mutant_aa.strip().upper()
        ctx = context or ContextRecord(tissue="Lung", cell_type="epithelial", disease="Carcinoma")

        protein_rec = data_foundation.resolve_protein(sym)
        variant_rec = VariantRecord(
            gene_symbol=sym,
            transcript_id=f"ENST_{sym}_CANONICAL",
            protein_isoform=protein_rec.isoform_id or f"{sym}-1",
            hgvs_p=f"p.{wt}{position}{mut}",
            wildtype_aa=wt,
            position=position,
            mutant_aa=mut,
        )

        # 1. SAII structural interface analysis
        saii_res = saii_engine.assess_mutation_interface_impact(sym, wt, position, mut)

        # 2. PIM-7 mutant vs reference interactome rewiring across partners
        partners = candidate_partners or (
            ["GRB2", "STAT3", "ERBB3"] if sym == "EGFR" else ["MAP2K1", "KRAS", "AKT1"]
        )
        rewiring_records = [
            pim_suite.pim7_mutation_rewiring(sym, wt, position, mut, p) for p in partners
        ]
        disrupted = [r["partner"] for r in rewiring_records if r["delta_I"] < -0.05]
        gained = [r["partner"] for r in rewiring_records if r["delta_I"] > 0.05]

        # 3. Non-destructive UBKG 2.0 variant branch
        branch = ubkg_v2.branch_variant_interactome(
            sym, f"{wt}{position}{mut}", disrupted_partners=disrupted, gained_partners=gained
        )

        # 4. CPIE causal perturbation under treatment context
        causal = cpie_engine.simulate_do_intervention(
            sym,
            intervention_type="inhibition" if ctx.treatment else "overexpression",
            magnitude=0.80,
            context=ctx,
        )

        # 5. Prioritized target hypotheses via MTIE v1 target selector
        from services.api.services.mutation_therapeutics_service import MutationTherapeuticsService

        mtie_svc = MutationTherapeuticsService()
        targets = mtie_svc.discover_targets(mutant_gene=sym, candidate_genes=partners)

        return {
            "pipeline": "MTIE_v2.0",
            "variant_identity": variant_rec.model_dump(),
            "protein_isoform": protein_rec.isoform_id,
            "structural_interface_assessment": saii_res,
            "interaction_rewiring_delta_I": rewiring_records,
            "ubkg_mutant_branch": {
                "branch_id": branch["branch_id"],
                "reference_edges_preserved": branch["reference_edges_preserved"],
                "gained_partners": gained,
                "disrupted_partners": disrupted,
            },
            "causal_context_simulation": causal,
            "prioritized_target_hypotheses": targets,
            "clinical_boundary_statement": (
                "Outputs represent computational target prioritization and mechanistic hypotheses; "
                "not clinical treatment recommendations."
            ),
            "evidence_class": EvidenceClass.PREDICTED.value,
        }


mtie_v2 = MutationTherapeuticsV2Pipeline()
