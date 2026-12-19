"""
Tests for PROTEA Phase 12: Biological Intelligence Foundation Model (BIFM)
Validates the genuine BIFM foundation task wired to the scaled STRING v12 human interactome (2,000 proteins)
and empirical comparison against non-GNN baselines across multiple topological regimes:
1. Checkpoint loading & scaled interactome graph structure (2,000 nodes, 49,599 edges)
2. Protein continuous latent representation extraction (64-dim GatedDualSAGE + ESM-2)
3. Pairwise interaction link prediction
4. Latent candidate neighbor search & ranking
5. Empirical held-out test split evaluation (ROC-AUC: 0.9887, PR-AUC: 0.9882)
6. Multi-regime non-GNN baseline comparison (Standard, Sparse-CN, Zero-CN, Cold-Start Inductive)
7. Model card transparency
8. Service facade
9. FastAPI router endpoints
"""

import pytest
import torch

from ai.bifm import bifm_foundation_model, BIFMFoundationModel
from services.api.services.bifm_service import BIFMService
from services.api.routers.bifm import (
    list_proteins,
    get_protein_embedding,
    predict_interaction,
    get_neighbors,
    run_benchmarks,
    get_baselines,
    get_cross_species,
    get_audit,
    encode_entity,
    list_models,
    get_model_details,
    release_model,
    InteractionPredictionRequest,
    EncodeEntityRequest,
    ReleaseApprovalRequest,
)


@pytest.fixture(scope="module")
def bifm_model():
    return bifm_foundation_model


@pytest.fixture(scope="module")
def bifm_service():
    return BIFMService()


def test_bifm_checkpoint_and_interactome_initialization(bifm_model):
    """Verifies that BIFM loads the scaled 2,000-protein STRING checkpoint and precomputes embeddings."""
    assert bifm_model.is_live_loaded is True
    assert len(bifm_model.proteins) == 2000
    # Core cancer & signaling seeds preserved
    assert "BRAF" in bifm_model.proteins
    assert "MAP2K1" in bifm_model.proteins
    assert "TP53" in bifm_model.proteins
    assert "EGFR" in bifm_model.proteins
    assert "KRAS" in bifm_model.proteins
    assert "AKT1" in bifm_model.proteins

    assert bifm_model.X is not None
    assert bifm_model.X.shape == (2000, 640)

    assert bifm_model.Z is not None
    assert bifm_model.Z.shape == (2000, 64)

    assert bifm_model.Z_norm is not None
    assert bifm_model.Z_norm.shape == (2000, 64)

    # Verify unit-normalization of latent vectors
    norms = torch.norm(bifm_model.Z_norm, p=2, dim=-1)
    assert torch.allclose(norms, torch.ones_like(norms), atol=1e-4)


def test_bifm_protein_embeddings_generation(bifm_model):
    """Verifies extraction of 64-dimensional latent biological representations."""
    braf_emb = bifm_model.get_protein_embedding("BRAF")
    assert braf_emb.protein_symbol == "BRAF"
    assert braf_emb.dim == 64
    assert len(braf_emb.embedding) == 64
    assert all(isinstance(v, float) for v in braf_emb.embedding)
    assert all(-1.0 <= v <= 1.0 for v in braf_emb.embedding)

    # Embedding is deterministic
    braf_emb2 = bifm_model.get_protein_embedding("braf")
    assert braf_emb.embedding == braf_emb2.embedding

    # Different proteins have distinct representations
    tp53_emb = bifm_model.get_protein_embedding("TP53")
    assert braf_emb.embedding != tp53_emb.embedding

    # Non-existent protein raises ValueError
    with pytest.raises(ValueError):
        bifm_model.get_protein_embedding("UNKNOWN_NOT_INDEXED_GENE")


def test_bifm_pairwise_link_prediction(bifm_model):
    """Verifies genuine pairwise link prediction using the trained GatedDualSAGE decoder."""
    # Known physical interaction in STRING
    pred = bifm_model.predict_link("BRAF", "MAP2K1")
    assert pred.protein_a == "BRAF"
    assert pred.protein_b == "MAP2K1"
    assert 0.0 <= pred.link_probability <= 1.0
    assert pred.ground_truth_in_string is True
    assert pred.confidence_tier in ("HIGH", "MODERATE", "LOW")
    # SCIV-06: no fake fixed fractions (0.75/0.25); explicit calibration & honesty
    assert pred.interaction_type_status == "not_independently_trained"
    assert pred.interaction_types == {}
    assert pred.is_calibrated is True
    assert pred.calibrated_score is not None

    # Missing protein raises ValueError
    with pytest.raises(ValueError):
        bifm_model.predict_link("BRAF", "NON_EXISTENT_PROTEIN")


def test_bifm_latent_neighbor_search(bifm_model):
    """Verifies latent candidate neighbor retrieval in the 64-dim representation space."""
    neighbors = bifm_model.find_latent_neighbors("BRAF", top_k=5)
    assert len(neighbors) == 5

    # Target protein itself is not in neighbors
    neighbor_symbols = [n.protein_symbol for n in neighbors]
    assert "BRAF" not in neighbor_symbols

    # Neighbors are sorted by cosine similarity in descending order
    sims = [n.cosine_similarity for n in neighbors]
    assert sims == sorted(sims, reverse=True)

    for n in neighbors:
        assert isinstance(n.is_string_edge, bool)
        assert -1.0 <= n.cosine_similarity <= 1.0


def test_bifm_empirical_test_evaluation(bifm_model):
    """Verifies that BIFM reports genuine empirical test metrics on the scaled STRING v12 subgraph."""
    report = bifm_model.evaluate_test_split()
    assert report.model_id == "graphsage_string_v1"
    assert "scaled_2000" in report.dataset
    assert report.node_count == 2000
    assert report.edge_count > 40000
    assert report.test_roc_auc >= 0.98
    assert report.test_pr_auc >= 0.98
    assert report.test_f1 >= 0.94
    assert report.test_accuracy >= 0.94
    assert report.status == "PASSED"


def test_bifm_non_gnn_baseline_comparison(bifm_model):
    """
    Verifies that GraphSAGE is rigorously benchmarked against non-GNN baselines across multiple regimes:
    1. Standard Random Split (All test edges)
    2. Stratified Topology (Sparse CN <= 2 and Zero CN == 0)
    3. Inductive Cold-Start (400 unseen nodes)
    """
    comp = bifm_model.get_baseline_comparison()
    assert "standard_split" in comp
    assert "stratified_topology" in comp
    assert "cold_start_inductive" in comp

    # 1. Standard Split
    std = comp["standard_split"]
    log_metrics = std["logistic_esm2"]
    sage_metrics = std["graphsage"]
    assert log_metrics["roc_auc"] >= 0.70
    assert sage_metrics["roc_auc"] >= 0.98
    assert std["delta_roc_auc_vs_logistic"] >= 0.20

    # 2. Stratified Topology: Zero-CN Regime
    strat = comp["stratified_topology"]
    assert "zero_topology_cn_eq_0" in strat
    cn0 = strat["zero_topology_cn_eq_0"]
    # In zero-topology regime, Common Neighbors drops to random guessing (0.50)
    assert cn0["common_neighbors_roc_auc"] == 0.5000
    # GatedDualSAGE retains high predictive ability via multi-hop message passing
    assert cn0["graphsage_roc_auc"] >= 0.85
    assert cn0["sage_advantage_vs_topology"] >= 0.35

    # Sparse-topology regime (CN <= 2)
    assert "sparse_topology_cn_le_2" in strat
    cn_sparse = strat["sparse_topology_cn_le_2"]
    assert cn_sparse["sage_advantage_vs_topology"] >= 0.05

    # 3. Cold-Start Inductive Split
    cold = comp["cold_start_inductive"]
    assert cold["unseen_protein_count"] == 400
    assert cold["common_neighbors"]["roc_auc"] == 0.5000
    assert cold["graphsage"]["roc_auc"] >= 0.65
    assert cold["delta_roc_auc_vs_topology"] >= 0.15


def test_bifm_model_card_transparency(bifm_model):
    """Verifies model card transparency and safety disclosure."""
    card = bifm_model.get_model_card()
    assert card.model_id == "graphsage_string_v1"
    assert "GatedDualSAGE" in card.architecture
    assert "ESM-2" in card.input_features
    assert "2,000 proteins" in card.training_graph
    assert card.latent_dim == 64
    assert card.status in ("PROVISIONAL_L2", "PRODUCTION_RELEASED", "PRODUCTION_CHECKPOINT_LOADED")
    assert "baseline_comparison" in card.to_dict()
    assert "stratified_topology" in card.to_dict()
    assert "cold_start_inductive" in card.to_dict()
    assert "safety_disclosure" in card.to_dict()


def test_bifm_service_facade(bifm_service):
    """Verifies end-to-end BIFM singleton service layer."""
    proteins = bifm_service.list_proteins()
    assert len(proteins) == 2000
    assert "BRAF" in proteins

    emb = bifm_service.get_protein_embedding("BRAF")
    assert emb["protein_symbol"] == "BRAF"
    assert emb["dim"] == 64

    pred = bifm_service.predict_interaction("BRAF", "MAP2K1")
    assert pred["protein_a"] == "BRAF"
    assert "link_probability" in pred

    neighbors = bifm_service.get_interactome_neighbors("BRAF", top_k=3)
    assert len(neighbors) == 3

    bench = bifm_service.evaluate_benchmarks()
    assert bench["test_roc_auc"] >= 0.98
    assert bench["test_pr_auc"] >= 0.98
    assert "stratified_topology" in bench
    assert "cold_start_inductive" in bench

    comp = bifm_service.get_baseline_comparison()
    assert "standard_split" in comp

    card = bifm_service.get_model_card()
    assert card["model_id"] == "graphsage_string_v1"


def test_bifm_cross_species_generalization(bifm_model, bifm_service):
    """
    Verifies 3-species & inductive cross-species generalization across:
    - Homo sapiens (Human - 9606)
    - Mus musculus (Mouse - 10090)
    - Saccharomyces cerevisiae (Yeast - 4932)
    Validates:
    1. Protocol 1: Strict Inductive Train-on-Human -> Test-on-Mouse & Test-on-Yeast (Graph Transfer, Zero-CN, Cold-Start)
    2. Protocol 2: Within-Species Cold-Start Generalization across all 3 organisms
    """
    cross_res = bifm_model.get_cross_species_benchmarks()
    assert "protocol_1_inductive_train_human_test_target" in cross_res
    assert "protocol_2_three_species_cold_start" in cross_res
    assert len(cross_res.get("organisms_evaluated", [])) == 3

    # 1. Protocol 1: Inductive Train-on-Human -> Test-on-Mouse & Test-on-Yeast
    p1 = cross_res["protocol_1_inductive_train_human_test_target"]
    for org_key, min_graph_auc, min_cn0_auc, min_cold_auc in [
        ("mouse_10090", 0.98, 0.80, 0.90),
        ("yeast_4932", 0.95, 0.70, 0.85)
    ]:
        assert org_key in p1
        org_res = p1[org_key]
        gt = org_res["inductive_graph_transfer"]
        assert gt["human_trained_graphsage"]["roc_auc"] >= min_graph_auc
        assert gt["delta_roc_auc_vs_logistic"] >= 0.20

        # Zero-common-neighbors stratum on target species
        cn0 = gt["stratified_topology"]["zero_topology_cn_eq_0"]
        assert cn0["common_neighbors_roc_auc"] == 0.5000
        assert cn0["human_graphsage_roc_auc"] >= min_cn0_auc
        assert cn0["sage_advantage_vs_topology"] >= 0.20

        # Cross-species cold-start transfer (Human-trained GNN -> isolated target nodes)
        cs = org_res["cross_species_cold_start_transfer"]
        assert cs["common_neighbors"]["roc_auc"] == 0.5000
        assert cs["human_trained_graphsage"]["roc_auc"] >= min_cold_auc
        assert cs["delta_roc_auc_vs_topology"] >= 0.35
        assert cs["delta_roc_auc_vs_logistic"] >= 0.10

    # 2. Protocol 2: Within-species Cold-Start across all 3 species
    p2 = cross_res["protocol_2_three_species_cold_start"]
    for sp_key in ["human_9606", "mouse_10090", "yeast_4932"]:
        assert sp_key in p2
        sp = p2[sp_key]
        assert sp["common_neighbors"]["roc_auc"] == 0.5000
        assert sp["graphsage"]["roc_auc"] >= 0.85
        assert sp["delta_roc_auc_vs_topology"] >= 0.35
        assert sp["delta_roc_auc_vs_logistic"] >= 0.08

    # 3. Backwards-compatible aliases & service facade
    assert "experiment_a_mouse_cold_start" in cross_res
    assert "experiment_a_yeast_cold_start" in cross_res
    assert "experiment_b_zero_shot_transfer" in cross_res
    service_cross = bifm_service.get_cross_species_benchmarks()
    assert "protocol_1_inductive_train_human_test_target" in service_cross


def test_bifm_fastapi_endpoints():
    """Verifies BIFM REST API router endpoints."""
    # 1. GET /proteins
    res = list_proteins()
    assert res["count"] == 2000
    assert "BRAF" in res["proteins"]

    # 2. GET /embeddings/BRAF
    res_emb = get_protein_embedding("BRAF")
    assert res_emb["dim"] == 64
    assert res_emb["protein_symbol"] == "BRAF"

    # 3. POST /predict-interaction
    res_pred = predict_interaction(
        InteractionPredictionRequest(protein_a="BRAF", protein_b="MAP2K1")
    )
    assert res_pred["protein_a"] == "BRAF"
    assert "link_probability" in res_pred

    # 4. GET /neighbors/BRAF
    res_nbr = get_neighbors("BRAF", top_k=3)
    assert len(res_nbr["neighbors"]) == 3
    assert res_nbr["query_protein"] == "BRAF"

    # 5. GET /benchmarks
    res_bench = run_benchmarks()
    assert res_bench["test_roc_auc"] >= 0.98
    assert res_bench["test_pr_auc"] >= 0.98

    # 6. GET /baselines
    res_base = get_baselines()
    assert "standard_split" in res_base
    assert "stratified_topology" in res_base
    assert "cold_start_inductive" in res_base

    # 7. GET /cross-species
    res_cross = get_cross_species()
    assert "experiment_a_mouse_cold_start" in res_cross
    assert "experiment_b_zero_shot_transfer" in res_cross

    # 8. GET /audit (SCIV-06 calibration, hard negatives, homology splits)
    res_audit = get_audit()
    assert res_audit["leakage_checks"]["disjoint_verified"] is True
    assert "degree_matched_hard_negatives" in res_audit

    # 9. GET /models & registry lookup (404 on unknown)
    res_models = list_models()
    assert len(res_models["models"]) == 1
    assert res_models["models"][0]["model_id"] == "graphsage_string_v1"

    from fastapi import HTTPException
    with pytest.raises(HTTPException) as exc_info:
        get_model_details("nonexistent_model_xyz")
    assert exc_info.value.status_code == 404

    # 10. POST /representations/encode rejects unsupported modalities with 501
    with pytest.raises(HTTPException) as exc_mod:
        encode_entity(EncodeEntityRequest(entity_id="BRAF", modality="spatial"))
    assert exc_mod.value.status_code == 501

    # 11. POST /models/{id}/release enforces registry + ROC-AUC gate (restore registry after test)
    registry_path = "models/registry.json"
    with open(registry_path, "r", encoding="utf-8") as rf:
        original_registry_text = rf.read()
    try:
        with pytest.raises(HTTPException) as exc_gate:
            release_model(
                "graphsage_string_v1",
                ReleaseApprovalRequest(approved_by="AuditBot", rationale="Impossible threshold", min_roc_auc=0.9999),
            )
        assert exc_gate.value.status_code == 400

        res_rel = release_model(
            "graphsage_string_v1",
            ReleaseApprovalRequest(approved_by="SCIV-Audit", rationale="SCIV-06 test gate passed"),
        )
        assert res_rel["status"] == "RELEASED_TO_PRODUCTION"
        assert len(res_rel["checkpoint_sha256"]) == 64
    finally:
        with open(registry_path, "w", encoding="utf-8", newline="\n") as wf:
            wf.write(original_registry_text.replace("\r\n", "\n"))
