"""
PROTEA Programme 7 (C4) — Spatiotemporal Biological Intelligence (SBI)
Models spatial neighborhoods, cell-type communication hypotheses, and
dynamic interaction trajectories G_t = (V, E_t) across cellular states and time.
"""

from __future__ import annotations

import math
from typing import Any, Dict, List, Optional

import numpy as np
from packages.biological_contracts import ContextRecord, EvidenceClass
from ai.context_interactome.engine import caie_engine


class SpatiotemporalBiologicalEngine:
    """SBI engine building spatial cell graphs and dynamic temporal interactomes."""

    def build_temporal_interactome_trajectory(
        self,
        proteins: List[str],
        timepoints_hours: List[float],
        tissue: str = "Lung",
        treatment: Optional[str] = None,
        treatment_start_hour: float = 2.0,
    ) -> Dict[str, Any]:
        """Constructs G_t = (V, E_t) over time showing treatment-induced edge rewiring."""
        nodes = [p.strip().upper() for p in proteins]
        snapshots: List[Dict[str, Any]] = []

        for t in sorted(timepoints_hours):
            active_treatment = treatment if (treatment and t >= treatment_start_hour) else None
            # Compensatory bypass strengthens later in treatment exposure (e.g. >= 12h)
            ctx = ContextRecord(
                tissue=tissue,
                treatment=active_treatment,
                timepoint_hours=t,
                ptm_state="phosphorylated" if t >= 0.5 else "basal",
            )
            edges_t: List[Dict[str, Any]] = []
            for i in range(len(nodes)):
                for j in range(i + 1, len(nodes)):
                    res = caie_engine.predict_contextual_interaction(nodes[i], nodes[j], ctx)
                    score = res["contextual_probability"]
                    # Time-dependent adaptation factor for bypass links under prolonged drug exposure
                    if active_treatment and {nodes[i], nodes[j]} == {"ERBB3", "PIK3CA"} and t >= 12.0:
                        score = min(0.98, score * 1.15)
                    edges_t.append(
                        {
                            "source": nodes[i],
                            "target": nodes[j],
                            "weight": round(score, 4),
                            "active": score >= 0.50,
                        }
                    )
            snapshots.append(
                {
                    "timepoint_hours": t,
                    "active_treatment": active_treatment,
                    "edges": edges_t,
                    "active_edge_count": sum(1 for e in edges_t if e["active"]),
                }
            )

        return {
            "nodes": nodes,
            "tissue": tissue,
            "treatment": treatment,
            "snapshots": snapshots,
            "inference_methodology": "caie_time_conditioned_rule_projection",
            "limitation": "Generated from static CAIE biological priors rather than fitted longitudinal proteomics time courses.",
            "evidence_class": EvidenceClass.INFERRED.value,
        }

    def analyze_spatial_microenvironment(
        self,
        cell_coordinates: List[Dict[str, Any]],
        radius_um: float = 50.0,
    ) -> Dict[str, Any]:
        """
        Builds Euclidean spatial neighborhood graph and Moran's I spatial autocorrelation
        for cell-state signaling niches.
        """
        n = len(cell_coordinates)
        if n < 3:
            raise ValueError("At least 3 spatial cells/spots are required for spatial neighborhood analysis.")

        coords = np.array(
            [[float(c.get("x", c.get("x_um", 0.0))), float(c.get("y", c.get("y_um", 0.0)))] for c in cell_coordinates],
            dtype=float,
        )
        signals = np.array(
            [float(c.get("pathway_activity", c.get("pathway_score", 0.0))) for c in cell_coordinates],
            dtype=float,
        )

        w = np.zeros((n, n), dtype=float)
        edges: List[Dict[str, Any]] = []
        for i in range(n):
            for j in range(i + 1, n):
                dist = float(np.linalg.norm(coords[i] - coords[j]))
                if dist <= radius_um:
                    weight = math.exp(-(dist * dist) / (2.0 * (radius_um / 2.0) ** 2))
                    w[i, j] = w[j, i] = weight
                    edges.append(
                        {
                            "cell_a": cell_coordinates[i].get("cell_id", f"cell_{i}"),
                            "cell_b": cell_coordinates[j].get("cell_id", f"cell_{j}"),
                            "distance_um": round(dist, 2),
                            "proximity_weight": round(weight, 4),
                        }
                    )

        # Compute Moran's I
        z = signals - np.mean(signals)
        s0 = float(np.sum(w))
        denom = float(np.sum(z * z))
        morans_i = 0.0
        if s0 > 0 and denom > 1e-12:
            morans_i = float((n / s0) * (z @ w @ z) / denom)

        return {
            "cell_count": n,
            "neighborhood_edges_count": len(edges),
            "neighborhood_edges": edges[:50],
            "morans_i": round(morans_i, 4),
            "inference_methodology": "euclidean_spatial_graph_morans_i",
            "disclaimer": "Spatial proximity does not prove direct physical intracellular signaling without ligand-receptor and contact evidence.",
            "evidence_class": EvidenceClass.INFERRED.value,
        }


sbi_engine = SpatiotemporalBiologicalEngine()
