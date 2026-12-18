"""BIEL Scientific Policy Gate: enforces epistemic and calibration invariants across workflows."""

from typing import Any, Dict, List
from packages.biological_contracts import (
    EvidenceClass,
    PredictionResult,
    ScientificArtifact,
)


class ScientificPolicyError(ValueError):
    """Raised when a workflow output violates PROTEA scientific integrity policies."""


class ScientificPolicyGate:
    """Enforces comprehensive epistemic hygiene across BIEL predictions and artifacts."""

    def validate_prediction(self, pred: PredictionResult) -> PredictionResult:
        if (
            pred.provenance.evidence_class == EvidenceClass.OBSERVED
            and pred.model_ref is not None
        ):
            raise ScientificPolicyError(
                "Model predictions must use EvidenceClass.PREDICTED or EvidenceClass.INFERRED, never OBSERVED."
            )

        score_type_lower = pred.score_type.lower()
        claims_calibrated = (
            "calibrated" in score_type_lower
            or score_type_lower == "biological_probability"
        )
        if not pred.uncertainty.calibrated:
            if claims_calibrated:
                raise ScientificPolicyError(
                    f"Uncalibrated score cannot carry score_type='{pred.score_type}'."
                )
            if pred.calibrated_score is not None:
                raise ScientificPolicyError(
                    "calibrated_score must be None when uncertainty.calibrated is False."
                )
        else:
            if pred.calibrated_score is None:
                raise ScientificPolicyError(
                    "uncertainty.calibrated is True but calibrated_score is None."
                )
            if not pred.uncertainty.calibration_method:
                raise ScientificPolicyError(
                    "uncertainty.calibrated is True but calibration_method is missing."
                )

        if (
            pred.provenance.content_sha256 is not None
            and len(pred.provenance.content_sha256) != 64
        ):
            raise ScientificPolicyError(
                "Provenance content_sha256 must be a valid 64-character SHA-256 hex digest."
            )
        return pred

    def validate_artifact(self, artifact: ScientificArtifact) -> ScientificArtifact:
        if not artifact.provenance.trace_id:
            raise ScientificPolicyError("Artifact provenance must include a trace_id.")
        if (
            not artifact.provenance.content_sha256
            or len(artifact.provenance.content_sha256) != 64
        ):
            raise ScientificPolicyError(
                "Artifact provenance must include a valid 64-hex SHA-256 digest."
            )
        return artifact

    def validate_interaction_taxonomy(
        self,
        declared_category: str,
        evidence_source: str,
        is_coexpression_only: bool = False,
    ) -> None:
        if is_coexpression_only and declared_category == "physical_binary_ppi":
            raise ScientificPolicyError(
                "Co-expression or functional correlation cannot be labeled 'physical_binary_ppi'."
            )
        if (
            "string_functional_only" in evidence_source.lower()
            and declared_category == "physical_binary_ppi"
        ):
            raise ScientificPolicyError(
                "STRING functional-only association must be tagged 'functional_association', not 'physical_binary_ppi'."
            )

    def validate_payload_inputs(
        self, workflow_name: str, payload: Dict[str, Any], required_keys: List[str]
    ) -> None:
        missing = [k for k in required_keys if not payload.get(k)]
        if missing:
            raise ValueError(
                f"Workflow '{workflow_name}' missing required input fields: {missing}"
            )


policy_gate = ScientificPolicyGate()
