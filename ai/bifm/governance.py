"""
PROTEA Section 12 — Model Governance & Maturity Registry (L0-L4)
Tracks explicit L0-L4 maturity levels, checkpoint hashes, calibration/OOD verification,
and human release approval events.
"""

from typing import Dict, List
from packages.biological_contracts import MaturityLevel, ModelCardGovernance


class ModelGovernanceRegistry:
    """Authoritative governance catalog enforcing L0-L4 biological model promotion rules."""

    def __init__(self):
        self._cards: Dict[str, ModelCardGovernance] = {
            "graphsage_string_v1": ModelCardGovernance(
                model_id="graphsage_string_v1",
                version="2.1.0",
                maturity_level=MaturityLevel.L2_SCIENTIFICALLY_BENCHMARKED,
                permitted_use="Research interactome candidate prioritization & hypothesis generation within 2,000-protein STRING subgraph or inductive ESM-2 inputs.",
                checkpoint_sha256="verified_at_runtime",
                supported_input_domain="Homo sapiens STRING v12 physical subgraph (2,000 proteins) & 640-dim ESM-2 vectors.",
                unsupported_input_domain="Quantitative binding affinity K_D, wet-lab causality claims, or clinical diagnosis.",
                calibration_status="temperature_scaling_val_fitted (T=1.1611, ECE=0.0097)",
                uncertainty_method="Validation-fitted Temperature Scaling + neighbor disagreement epistemic score",
                known_failure_modes=[
                    "Assay-bias in curated STRING edges vs cold-start dark proteins",
                    "Fixed physical vs functional interaction subtype head is not independently trained",
                ],
                release_approved=False,
            ),
            "caie_context_interactome_v1": ModelCardGovernance(
                model_id="caie_context_interactome_v1",
                version="1.0.0",
                maturity_level=MaturityLevel.L2_SCIENTIFICALLY_BENCHMARKED,
                permitted_use="Context-conditioned tissue/treatment/PTM interaction hypothesis adjustment.",
                supported_input_domain="Structured ContextRecord queries over human signaling genes.",
                unsupported_input_domain="Untested primary patient biopsies without expression quantification.",
                calibration_status="Heuristic context modulation calibrated on intrinsic BIFM probability prior",
                uncertainty_method="Missing context-dimension uncertainty penalty",
                known_failure_modes=["Sensitive to missing quantitative protein abundance data"],
                release_approved=False,
            ),
            "unified_bifm_fusion_v2": ModelCardGovernance(
                model_id="unified_bifm_fusion_v2",
                version="2.0.0",
                maturity_level=MaturityLevel.L1_TECHNICALLY_VERIFIED,
                permitted_use="Cross-modal shared/private representation fusion & benchmark comparison against specialist baselines.",
                supported_input_domain="Aligned sequence (24d) + interactome (64d) + context representations.",
                unsupported_input_domain="Standalone replacement for trained GatedDualSAGE or experimental assay data.",
                calibration_status="Requires task-head calibration prior to L3 promotion",
                uncertainty_method="Modality-dropout variance & specialist baseline comparison",
                known_failure_modes=["Underperforms trained GatedDualSAGE on pure topology without fine-tuning"],
                release_approved=False,
            ),
        }

    def list_cards(self) -> List[Dict]:
        return [c.model_dump() for c in self._cards.values()]

    def promote_maturity(
        self, model_id: str, target_level: MaturityLevel, approved_by: str, rationale: str
    ) -> Dict:
        if model_id not in self._cards:
            raise KeyError(f"Model '{model_id}' not registered in governance catalog.")
        if not approved_by.strip() or not rationale.strip():
            raise ValueError("Human approver and rationale required.")
        card = self._cards[model_id]
        if target_level in (
            MaturityLevel.L3_INDEPENDENTLY_VALIDATED,
            MaturityLevel.L4_PRODUCTION_RELEASED,
        ) and (
            "uncalibrated" in card.calibration_status.lower()
            or "requires task-head calibration" in card.calibration_status.lower()
        ):
            raise ValueError(f"Cannot promote uncalibrated model '{model_id}' to {target_level.value}.")
        card.maturity_level = target_level
        card.release_approved = target_level in (
            MaturityLevel.L3_INDEPENDENTLY_VALIDATED,
            MaturityLevel.L4_PRODUCTION_RELEASED,
        )
        return {"model_id": model_id, "new_maturity": card.maturity_level.value, "approved_by": approved_by}


governance_registry = ModelGovernanceRegistry()
