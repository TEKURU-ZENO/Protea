"""BIEL Scientific Policy Gate: prevents uncalibrated scores or predictions from masquerading as observed biology."""

from typing import Any, Dict, List
from packages.biological_contracts import EvidenceClass, PredictionResult


class ScientificPolicyError(ValueError):
    """Raised when a workflow output violates PROTEA scientific integrity policies."""


class ScientificPolicyGate:
    """Enforces epistemic hygiene across BIEL workflow results."""

    def validate_prediction(self, pred: PredictionResult) -> PredictionResult:
        if (
            pred.provenance.evidence_class == EvidenceClass.OBSERVED
            and pred.model_ref is not None
        ):
            raise ScientificPolicyError(
                "Model predictions must use EvidenceClass.PREDICTED or EvidenceClass.INFERRED, never OBSERVED."
            )
        if (
            not pred.uncertainty.calibrated
            and pred.score_type == "biological_probability"
        ):
            raise ScientificPolicyError(
                "Uncalibrated model scores cannot be labeled 'biological_probability'."
            )
        return pred

    def validate_payload_inputs(
        self, workflow_name: str, payload: Dict[str, Any], required_keys: List[str]
    ) -> None:
        missing = [k for k in required_keys if not payload.get(k)]
        if missing:
            raise ValueError(
                f"Workflow '{workflow_name}' missing required input fields: {missing}"
            )


policy_gate = ScientificPolicyGate()
