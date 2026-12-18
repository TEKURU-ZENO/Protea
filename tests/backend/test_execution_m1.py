"""
PROTEA BIEL, M1–M5 End-to-End Integration, P0 Fix Verification & Persistence Suite
"""

import time
import numpy as np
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
from services.api.biological_execution.jobs import JobManager
from services.api.biological_execution.policies import ScientificPolicyError, policy_gate
from services.api.core.config import Settings
from services.api.main import app


client = TestClient(app)


def test_scientific_policy_gate_enforces_all_invariants():
    entity_a = BiologicalEntityRef(entity_id="symbol:BRAF", entity_type="protein", symbol="BRAF")
    entity_b = BiologicalEntityRef(entity_id="symbol:MAP2K1", entity_type="protein", symbol="MAP2K1")
    model_ref = ModelRef(model_id="graphsage_string_v1", model_family="GatedDualSAGE", version="2.1.0")
    pred_prov = ProvenanceEnvelope(
        pipeline_stage="M1.2_interactome_link_prediction",
        evidence_class=EvidenceClass.PREDICTED,
    )

    # 1. Uncalibrated uncertainty with calibrated score_type label
    with pytest.raises(ScientificPolicyError):
        policy_gate.validate_prediction(
            PredictionResult(
                task="link_prediction",
                entities=[entity_a, entity_b],
                raw_score=0.91,
                calibrated_score=None,
                score_type="calibrated_interaction_probability",
                prediction_label="interacting",
                uncertainty=UncertaintyEstimate(calibrated=False, calibration_method=None),
                model_ref=model_ref,
                provenance=pred_prov,
            )
        )

    # 2. Uncalibrated uncertainty carrying non-None calibrated_score
    with pytest.raises(ScientificPolicyError):
        policy_gate.validate_prediction(
            PredictionResult(
                task="link_prediction",
                entities=[entity_a, entity_b],
                raw_score=0.91,
                calibrated_score=0.89,
                score_type="uncalibrated_model_score",
                prediction_label="interacting",
                uncertainty=UncertaintyEstimate(calibrated=False, calibration_method=None),
                model_ref=model_ref,
                provenance=pred_prov,
            )
        )

    # 3. Calibrated=True missing calibration_method
    with pytest.raises(ScientificPolicyError):
        policy_gate.validate_prediction(
            PredictionResult(
                task="link_prediction",
                entities=[entity_a, entity_b],
                raw_score=0.91,
                calibrated_score=0.89,
                score_type="calibrated_interaction_probability",
                prediction_label="interacting",
                uncertainty=UncertaintyEstimate(calibrated=True, calibration_method=None),
                model_ref=model_ref,
                provenance=pred_prov,
            )
        )

    # 4. Model output claiming EvidenceClass.OBSERVED
    with pytest.raises(ScientificPolicyError):
        policy_gate.validate_prediction(
            PredictionResult(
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
        )


def test_biel_m1_single_calibration_inductive_and_replay(monkeypatch):
    wf_res = client.get("/api/v1/execution/workflows")
    assert wf_res.status_code == 200
    wf_names = [w["workflow_name"] for w in wf_res.json()["workflows"]]
    for required in (
        "protein_to_interactome",
        "pathway_enrichment",
        "interactome_to_mechanism",
        "mapk_simulation",
        "mutation_to_therapeutic",
        "multiomics_to_evolution",
    ):
        assert required in wf_names

    # Baseline indexed run (P0-01 + P0-02): must NOT double calibrate & must document indexed lookup
    res = client.post(
        "/api/v1/execution/m1/protein-to-interactome",
        json={"protein_a": "BRAF", "protein_b": "MAP2K1", "top_k": 5},
    )
    assert res.status_code == 200
    artifact = res.json()
    pred = artifact["payload"]["prediction"]
    assert "raw_logit" in pred["details"]
    assert pred["details"]["inductive_sequence_used"] is False
    assert artifact["payload"]["feature_trace"]["pipeline_stage"] == "M1.1_indexed_feature_lookup"

    # Compare against direct single-pass BIFM prediction to guarantee zero double calibration
    direct = client.post(
        "/api/v1/bifm/predict-interaction",
        json={"protein_a": "BRAF", "protein_b": "MAP2K1"},
    ).json()
    assert abs(pred["raw_score"] - direct["raw_probability"]) < 1e-4
    assert abs(pred["calibrated_score"] - direct["calibrated_score"]) < 1e-4

    # Verify content-addressed retrieval & provenance lineage replay
    get_res = client.get(f"/api/v1/execution/artifacts/{artifact['artifact_id']}")
    assert get_res.status_code == 200
    replay_res = client.get(f"/api/v1/execution/artifacts/{artifact['artifact_id']}/replay")
    assert replay_res.status_code == 200
    assert replay_res.json()["integrity_verified"] is True
    assert len(replay_res.json()["lineage_chain"]) >= 1

    # Inductive sequence path: test real node injection when ESM-2 adapter returns 640-dim vector
    from ai.protein_foundation.registry import registry

    class _FixtureESM2:
        def embed(self, seq: str):
            rng = np.random.default_rng(7)
            vec = rng.normal(0.0, 0.2, size=(640,)).astype(np.float32)
            return {"pooled": vec, "per_residue": vec[None, :]}

    monkeypatch.setattr(registry, "get", lambda _name: _FixtureESM2())
    ind_res = client.post(
        "/api/v1/execution/m1/protein-to-interactome",
        json={
            "protein_a": "NOVEL_SYNTH_KINASE",
            "protein_b": "MAP2K1",
            "sequence": "MAALSGGGGGGAEPGQALFNGDMEPEAGAGAGAAASSAADPAIPEEVWNIKQMIK",
            "top_k": 3,
        },
    )
    assert ind_res.status_code == 200
    ind_art = ind_res.json()
    assert ind_art["payload"]["prediction"]["details"]["inductive_sequence_used"] is True
    assert ind_art["payload"]["feature_trace"]["pipeline_stage"] == "M1.1_live_esm2_sequence_encoding"

    # P0-01 regression: unindexed protein without explicit protein_b MUST fail loudly, never substitute TP53
    missing_partner_res = client.post(
        "/api/v1/execution/m1/protein-to-interactome",
        json={
            "protein_a": "NOVEL_SYNTH_KINASE",
            "sequence": "MAALSGGGGGGAEPGQALFNGDMEPEAGAGAGAAASSAADPAIPEEVWNIKQMIK",
            "top_k": 3,
        },
    )
    assert missing_partner_res.status_code == 400
    assert "Explicit 'protein_b' is required" in missing_partner_res.json()["detail"]


def test_biel_m2_m3_m4_m5_workflows_including_mapk_fix():
    # P0-04 + M3: mapk_simulation
    m3 = client.post(
        "/api/v1/execution/workflows/run",
        json={"workflow_name": "mapk_simulation", "payload": {"duration": 30.0, "ras_gtp": 0.6}},
    )
    assert m3.status_code == 200
    assert m3.json()["payload"]["conservation_checks"]["conserved"] is True

    # M2: interactome_to_mechanism
    m2 = client.post(
        "/api/v1/execution/workflows/run",
        json={"workflow_name": "interactome_to_mechanism", "payload": {"focal_protein": "TP53", "top_k": 6}},
    )
    assert m2.status_code == 200
    assert len(m2.json()["payload"]["neighborhood_genes"]) == 7

    # M4: mutation_to_therapeutic
    m4 = client.post(
        "/api/v1/execution/workflows/run",
        json={
            "workflow_name": "mutation_to_therapeutic",
            "payload": {"gene_symbol": "BRAF", "wildtype_aa": "V", "position": 600, "mutant_aa": "E"},
        },
    )
    assert m4.status_code == 200
    assert "clinical_disclaimer" in m4.json()["payload"]

    # M5: multiomics_to_evolution
    m5 = client.post(
        "/api/v1/execution/workflows/run",
        json={"workflow_name": "multiomics_to_evolution", "payload": {"gene_symbol": "BRAF", "partner_symbol": "MAP2K1"}},
    )
    assert m5.status_code == 200
    assert "coverage_uncertainty" in m5.json()["payload"]


def test_durable_sqlite_job_persistence_and_idempotency(tmp_path):
    db_file = str(tmp_path / "jobs.db")
    jm1 = JobManager(max_workers=2, db_path=db_file)
    from services.api.biological_execution.workflows import run_mapk_simulation_workflow

    idem_key = "test-idem-key-001"
    j1 = jm1.submit("mapk_simulation", {"duration": 10.0}, run_mapk_simulation_workflow, idempotency_key=idem_key)
    j_dup = jm1.submit("mapk_simulation", {"duration": 10.0}, run_mapk_simulation_workflow, idempotency_key=idem_key)
    assert j1.job_id == j_dup.job_id

    for _ in range(40):
        cur = jm1.get_job(j1.job_id)
        if cur and cur.status.value in ("completed", "failed"):
            break
        time.sleep(0.05)

    # Fresh JobManager instance simulates process restart recovery from SQLite
    jm2 = JobManager(max_workers=2, db_path=db_file)
    recovered = jm2.get_job(j1.job_id)
    assert recovered is not None
    assert recovered.status.value == "completed"
    assert recovered.artifact_id is not None


def test_non_stub_interaction_and_human_approval_gate():
    inter_res = client.post(
        "/api/v1/interaction/predict",
        json={"protein_a": "BRAF", "protein_b": "MAP2K1"},
    )
    assert inter_res.status_code == 200
    data = inter_res.json()
    assert "interaction_probability" in data
    assert data["is_calibrated"] is True

    # P0-05: Agents orchestration MUST stop at HUMAN_APPROVAL_PENDING without auto-approving simulation
    agent_res = client.post(
        "/api/v1/agents/orchestrate",
        json={"research_goal": "Does EGFR inhibition trigger compensatory STAT3 feedback?"},
    )
    assert agent_res.status_code == 200
    agent_data = agent_res.json()
    assert agent_data["final_state"] == "HUMAN_APPROVAL_PENDING"
    assert agent_data["requires_explicit_approval"] is True
    assert agent_data["hypotheses_count"] >= 1

    # Explicit separate approval step advances to COMPLETED
    step_res = client.post(
        "/api/v1/research/step",
        json={"investigation_id": agent_data["investigation_id"], "user_approved": True},
    )
    assert step_res.status_code == 200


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
