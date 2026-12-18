"""
PROTEA Programme 9 — Digital Interactome Twin 2.0 Integration
Unifies SAII structure, CAIE context, SBI spatiotemporal trajectory, and CPIE causal predictions
into versioned context-specific Biological Twin state records.
"""

from typing import Any, Dict, List, Optional
from packages.biological_contracts import ContextRecord, EvidenceClass
from ai.context_interactome.engine import caie_engine
from ai.spatiotemporal.engine import sbi_engine
from ai.causal_perturbation.engine import cpie_engine


class DigitalTwinV2Builder:
    """Constructs context-specific, versioned biological twin snapshots."""

    def build_contextual_twin(
        self,
        seed_proteins: List[str],
        context: ContextRecord,
        timepoints_hours: Optional[List[float]] = None,
    ) -> Dict[str, Any]:
        nodes = [p.strip().upper() for p in seed_proteins]
        t_grid = timepoints_hours or [0.0, 2.0, 12.0, 24.0]
        temporal = sbi_engine.build_temporal_interactome_trajectory(
            nodes, t_grid, tissue=context.tissue or "Lung", treatment=context.treatment
        )
        # Pairwise context edge states at initial timepoint
        context_edges = []
        for i in range(len(nodes)):
            for j in range(i + 1, len(nodes)):
                c_out = caie_engine.predict_contextual_interaction(nodes[i], nodes[j], context)
                context_edges.append(c_out)

        causal_summary = (
            cpie_engine.simulate_do_intervention(nodes[0], "inhibition", context=context)
            if nodes
            else {}
        )

        return {
            "twin_version": "dit_v2.0",
            "context": context.model_dump(),
            "nodes": nodes,
            "contextual_edges": context_edges,
            "temporal_trajectory": temporal,
            "baseline_intervention_probe": causal_summary,
            "evidence_class": EvidenceClass.INFERRED.value,
        }


dit_v2 = DigitalTwinV2Builder()
