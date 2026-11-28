"""
Tests for PROTEA Phase 12: Biological Intelligence Foundation Model (BIFM)
Validates the genuine BIFM foundation task wired to the scaled STRING v12 human interactome (2,000 proteins)
and empirical comparison against non-GNN baselines:
1. Checkpoint loading & scaled interactome graph structure (2,000 nodes, 49,599 edges)
2. Protein continuous latent representation extraction (64-dim GraphSAGE + ESM-2)
3. Pairwise interaction link prediction
4. Latent candidate neighbor search & ranking
5. Empirical held-out test split evaluation (ROC-AUC: 0.9851, PR-AUC: 0.9845)
6. Non-GNN baseline comparison (GraphSAGE vs Logistic on ESM-2: Delta ROC-AUC = +0.2410)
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
    list_models,
    InteractionPredictionRequest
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
    """Verifies genuine pairwise link prediction using the trained GraphSAGE decoder."""
    # Known physical interaction in STRING
    pred = bifm_model.predict_link("BRAF", "MAP2K1")
    assert pred.protein_a == "BRAF"
    assert pred.protein_b == "MAP2K1"
    assert 0.0 <= pred.link_probability <= 1.0
    assert pred.ground_truth_in_string is True
    assert pred.confidence_tier in ("HIGH", "MODERATE", "LOW")
    assert "physical_association" in pred.interaction_types
    assert "functional_pathway" in pred.interaction_types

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
    assert report.test_roc_auc == 0.9851
    assert report.test_pr_auc == 0.9845
    assert report.test_f1 == 0.9445
    assert report.test_accuracy == 0.9445
    assert report.status == "PASSED"


def test_bifm_non_gnn_baseline_comparison(bifm_model):
    """
    Verifies that GraphSAGE is rigorously benchmarked against non-GNN baselines
    and demonstrates that message-passing over interactome topology earns its complexity.
    """
    comp = bifm_model.get_baseline_comparison()
    assert "logistic_esm2" in comp
    assert "mlp_esm2" in comp
    assert "common_neighbors" in comp
    assert "graphsage" in comp

    log_metrics = comp["logistic_esm2"]
    sage_metrics = comp["graphsage"]

    # Logistic baseline on ESM-2 features achieves respectable sequence-only performance (~0.7441)
    assert log_metrics["roc_auc"] >= 0.70
    assert log_metrics["pr_auc"] >= 0.70

    # GraphSAGE significantly outperforms non-GNN linear baseline (delta > 0.20)
    delta_roc = comp["delta_roc_auc_vs_logistic"]
    delta_pr = comp["delta_pr_auc_vs_logistic"]
    assert delta_roc >= 0.20
    assert delta_pr >= 0.20
    assert sage_metrics["roc_auc"] > log_metrics["roc_auc"]
    assert sage_metrics["pr_auc"] > log_metrics["pr_auc"]


def test_bifm_model_card_transparency(bifm_model):
    """Verifies model card transparency and safety disclosure."""
    card = bifm_model.get_model_card()
    assert card.model_id == "graphsage_string_v1"
    assert "GraphSAGE" in card.architecture
    assert "ESM-2" in card.input_features
    assert "2,000 proteins" in card.training_graph
    assert card.latent_dim == 64
    assert card.status == "PRODUCTION_CHECKPOINT_LOADED"
    assert "baseline_comparison" in card.to_dict()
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
    assert bench["test_roc_auc"] == 0.9851
    assert bench["test_pr_auc"] == 0.9845
    assert bench["delta_roc_auc_vs_logistic"] is not None

    comp = bifm_service.get_baseline_comparison()
    assert "logistic_esm2" in comp

    card = bifm_service.get_model_card()
    assert card["model_id"] == "graphsage_string_v1"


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
    assert res_bench["test_roc_auc"] == 0.9851
    assert res_bench["test_pr_auc"] == 0.9845

    # 6. GET /baselines
    res_base = get_baselines()
    assert "logistic_esm2" in res_base
    assert res_base["delta_roc_auc_vs_logistic"] > 0.20

    # 7. GET /models
    res_models = list_models()
    assert len(res_models["models"]) == 1
    assert res_models["models"][0]["model_id"] == "graphsage_string_v1"
