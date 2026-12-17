"""
PROTEA BIEL & Milestone M1 End-to-End Integration Test Suite
Tests canonical biological contracts, scientific policy enforcement, job lifecycle,
content-addressed artifacts, Protein-to-Interactome M1 flow, and production hardening policies.
"""

import time
import pytest
from fastapi.testclient import TestClient

from packages.biological_contracts import (
    BiologicalEntityRef,
    EvidenceClass,
    ModelRef,
    PredictionResult,
    ProvenanceEnvelope,
    UncertaintyEstimate,
)
from services.api.biological_execution.policies import ScientificPolicyError, policy_gate
from services.api.core.config import Settings
from services.api.main import app


client = TestClient(app)


def test_scientific_policy_gate_rejects_uncalibrated_and_mislabeled_outputs():
    entity_a = BiologicalEntityRef(entity_id="symbol:BRAF", entity_type="protein", symbol="BRAF")
    entity_b = BiologicalEntityRef(entity_id="symbol:MAP2K1", entity_type="protein", symbol="MAP2K1")
    model_ref = ModelRef(model_id="graphsage_string_v1", model_family="GatedDualSAGE", version="2.1.0")

    uncalibrated = PredictionResult(
        task="link_prediction",
        entities=[entity_a, entity_b],
        raw_score=0.91,
        calibrated_score=None,
        score_type="biological_probability",
        prediction_label="interacting",
        uncertainty=UncertaintyEstimate(calibrated=False, calibration_method=None),
        model_ref=model_ref,
        provenance=ProvenanceEnvelope(
            pipeline_stage="M1.2_interactome_link_prediction",
            evidence_class=EvidenceClass.PREDICTED,
        ),
    )
    with pytest.raises(ScientificPolicyError):
        policy_gate.validate_prediction(uncalibrated)

    mislabeled = PredictionResult(
        task="link_prediction",
        entities=[entity_a, entity_b],
        raw_score=0.91,
        calibrated_score=0.89,
        score_type="calibrated_interaction_probability",
        prediction_label="interacting",
        uncertainty=UncertaintyEstimate(calibrated=True, calibration_method="temperature_scaling"),
        model_ref=model_ref,
        provenance=ProvenanceEnvelope(
            pipeline_stage="M1.2_interactome_link_prediction",
            evidence_class=EvidenceClass.OBSERVED,
        ),
    )
    with pytest.raises(ScientificPolicyError):
        policy_gate.validate_prediction(mislabeled)


def test_biel_workflows_and_m1_protein_to_interactome_end_to_end():
    wf_res = client.get("/api/v1/execution/workflows")
    assert wf_res.status_code == 200
    wf_names = [w["workflow_name"] for w in wf_res.json()["workflows"]]
    assert "protein_to_interactome" in wf_names

    res = client.post(
        "/api/v1/execution/m1/protein-to-interactome",
        json={"protein_a": "BRAF", "protein_b": "MAP2K1", "top_k": 5},
    )
    assert res.status_code == 200
    artifact = res.json()

    assert artifact["artifact_id"].startswith("art-")
    assert len(artifact["provenance"]["content_sha256"]) == 64
    assert artifact["workflow_name"] == "protein_to_interactome"
    assert artifact["provenance"]["evidence_class"] == "predicted"
    assert artifact["provenance"]["pipeline_stage"] == "M1.2_interactome_link_prediction"

    pred = artifact["payload"]["prediction"]
    assert pred["score_type"] == "calibrated_interaction_probability"
    assert pred["calibrated_score"] is not None
    assert pred["details"]["interaction_type_status"] == "not_independently_trained"
    assert len(pred["details"]["top_latent_neighbors"]) == 5

    # Verify persisted content-addressed retrieval
    get_res = client.get(f"/api/v1/execution/artifacts/{artifact['artifact_id']}")
    assert get_res.status_code == 200
    assert get_res.json()["provenance"]["content_sha256"] == artifact["provenance"]["content_sha256"]


def test_biel_background_job_execution_and_cancellation():
    sub = client.post(
        "/api/v1/execution/jobs",
        json={"workflow_name": "protein_to_interactome", "payload": {"protein_a": "TP53", "top_k": 3}},
    )
    assert sub.status_code == 200
    job_id = sub.json()["job_id"]

    final_job = None
    for _ in range(40):
        status_res = client.get(f"/api/v1/execution/jobs/{job_id}")
        assert status_res.status_code == 200
        final_job = status_res.json()
        if final_job["status"] in ("completed", "failed", "cancelled"):
            break
        time.sleep(0.05)

    assert final_job is not None
    assert final_job["status"] == "completed"
    assert final_job["artifact_id"] is not None

    cancel_missing = client.post("/api/v1/execution/jobs/job_nonexistent/cancel")
    assert cancel_missing.status_code == 404


def test_non_stub_interaction_and_agents_routers():
    inter_res = client.post(
        "/api/v1/interaction/predict",
        json={"protein_a": "BRAF", "protein_b": "MAP2K1"},
    )
    assert inter_res.status_code == 200
    data = inter_res.json()
    assert "interaction_probability" in data
    assert data["status"] == "completed"
    assert data["is_calibrated"] is True

    agent_res = client.post(
        "/api/v1/agents/orchestrate",
        json={"research_goal": "Does EGFR inhibition trigger compensatory STAT3 feedback?"},
    )
    assert agent_res.status_code == 200
    agent_data = agent_res.json()
    assert "investigation_id" in agent_data
    assert agent_data["final_state"] == "COMPLETED"
    assert agent_data["hypotheses_count"] >= 1


def test_production_config_security_policies():
    prod_bad_secret = Settings(ENVIRONMENT="production")
    with pytest.raises(RuntimeError):
        prod_bad_secret.validate_production_policy()

    prod_bad_cors = Settings(
        ENVIRONMENT="production",
        CORS_ORIGINS="*",
        POSTGRES_URL="postgresql://u:strongpass123@db:5432/protea",
        NEO4J_PASSWORD="strongneo4jpassword123",
        MINIO_SECRET_KEY="strongminiosecret123",
    )
    prod_bad_cors.validate_production_policy()
    with pytest.raises(ValueError):
        _ = prod_bad_cors.cors_origins_list
