"""
PROTEA Master Blueprint — Complete 6-Layer Scientific & Engineering Verification Suite
Covers:
  1. Unit tests (Contracts, Data Foundation 2.0, UBKG 2.0, PIE 2.0)
  2. Integration tests (PIM-1..10, SAII, CAIE, SBI, CPIE, CSE 2.0, MTIE 2.0, EDALE, ABDE 2.0)
  3. Scientific policy & invariant tests (PIM-5 K_D block, Taxonomy physical/co-expression block,
     L3/L4 uncalibrated promotion block, non-destructive variant interactome branching)
  4. Quantitative benchmarks (CAIE > static prior, CPIE >= 90%, EDALE > random, Unified BIFM specialist gate)
  5. BIEL Flagship provenance & human-approval gate regression tests
  6. End-to-end FastAPI TestClient workflow execution tests (/api/v1/platform/*)
"""

import pytest
from fastapi.testclient import TestClient

from ai.ai_scientist.abde_v2 import ABDEV2DiscoverySynthesizer
from ai.bifm.governance import ModelGovernanceRegistry
from ai.bifm.unified_foundation import unified_bifm
from ai.causal_perturbation.engine import cpie_engine
from ai.context_interactome.engine import caie_engine
from ai.experimental_design.engine import edale_engine
from ai.protein_intelligence.representation import pie_v2
from ai.protein_interaction.pim_suite import PIMPolicyViolation, pim_suite
from ai.spatiotemporal.engine import sbi_engine
from ai.structure_intelligence.engine import saii_engine
from graph.knowledge_graph.ubkg2 import ubkg_v2
from packages.biological_contracts import ContextRecord, InteractionCategory, MaturityLevel
from pipelines.data_foundation.registry import data_foundation
from services.api.biological_execution.policies import ScientificPolicyError, policy_gate
from services.api.main import app


client = TestClient(app)


# Layer 1: Unit Tests
def test_layer1_data_foundation_ubkg2_and_pie2():
    egfr = data_foundation.resolve_protein("EGFR")
    assert egfr.gene_symbol == "EGFR"
    assert egfr.uniprot_accession == "P00533"
    assert egfr.sequence is not None and len(egfr.sequence) > 100
    assert data_foundation.get_domains("EGFR")

    snapshot = data_foundation.create_dataset_snapshot(
        "test_snapshot_v2", "proteomics_sequences", ["data/string/protein_sequences.json"]
    )
    assert len(snapshot.manifest_sha256) == 64

    phys = ubkg_v2.project_physical_graph()
    func = ubkg_v2.project_functional_graph()
    assert len(phys) > 0
    assert all(
        e["interaction_category"]
        in {
            InteractionCategory.PHYSICAL_BINARY_PPI.value,
            InteractionCategory.CO_COMPLEX_ASSOCIATION.value,
            InteractionCategory.DOMAIN_MEDIATED.value,
            InteractionCategory.ENZYME_SUBSTRATE.value,
            InteractionCategory.PTM_DEPENDENT.value,
        }
        for e in phys
    )
    assert len(func) > 0

    profile = pie_v2.build_multiscale_profile("EGFR")
    assert profile["representations"]["protein_biochemical_24d"]["dim"] == 24
    assert len(profile["representations"]["protein_biochemical_24d"]["vector"]) == 24
    assert profile["representations"]["interactome_latent"]["dim"] == 64
    assert len(profile["annotations"]["matched_slims"]) > 0


# Layer 2: Multi-Engine Integration Tests
def test_layer2_pim_saii_caie_sbi_cpie_edale_integration():
    ctx = ContextRecord(
        organism_taxid=9606,
        tissue="Lung",
        cell_type="epithelial",
        treatment="Osimertinib",
        ptm_state="phosphorylated",
    )
    pim10 = pim_suite.pim10_full_interaction_intelligence("EGFR", "GRB2", context=ctx)
    assert pim10["pim_module"] == "PIM-10_Uncertainty_Evidence_Intelligence"
    assert "mechanistic_evidence" in pim10
    assert pim10["epistemic_uncertainty"] >= 0.0
    assert pim10["aleatoric_uncertainty"] >= 0.0

    saii_res = saii_engine.evaluate_interface_compatibility("EGFR", "GRB2")
    assert "structural_confidence" in saii_res
    assert "interface_plausibility" in saii_res
    assert "experimental_evidence" in saii_res

    traj = sbi_engine.build_temporal_interactome_trajectory(
        ["EGFR", "GRB2", "ERBB3", "AKT1"],
        [0.0, 2.0, 12.0, 24.0],
        tissue="Lung",
        treatment="Osimertinib",
    )
    assert len(traj["snapshots"]) == 4

    spatial = sbi_engine.analyze_spatial_microenvironment(
        [
            {"cell_id": "c1", "x_um": 10, "y_um": 12, "cell_type": "epithelial", "pathway_score": 0.9},
            {"cell_id": "c2", "x_um": 20, "y_um": 18, "cell_type": "epithelial", "pathway_score": 0.85},
            {"cell_id": "c3", "x_um": 200, "y_um": 200, "cell_type": "fibroblast", "pathway_score": 0.15},
            {"cell_id": "c4", "x_um": 212, "y_um": 210, "cell_type": "fibroblast", "pathway_score": 0.12},
        ],
        radius_um=50.0,
    )
    assert "morans_i" in spatial
    assert "spatial proximity does not prove direct physical" in spatial["disclaimer"].lower()

    causal = cpie_engine.simulate_do_intervention("EGFR", "inhibition", 0.85, context=ctx)
    assert causal["target_protein"] == "EGFR"
    assert causal["do_value_delta"] == -0.85
    assert len(causal["compensatory_hypotheses"]) > 0

    hyps = [
        {"hypothesis_id": "H0", "prior_probability": 0.45},
        {"hypothesis_id": "H1", "prior_probability": 0.35},
        {"hypothesis_id": "H2", "prior_probability": 0.20},
    ]
    ranked = edale_engine.rank_experiments(hyps)
    assert ranked["recommended_experiment"]["requires_human_approval"] is True
    assert ranked["recommended_experiment"]["expected_information_gain"] > 0.0

    bayes = edale_engine.ingest_experimental_result([0.45, 0.35, 0.20], [0.88, 0.25, 0.30], True)
    assert bayes["entropy_reduction_bits"] >= 0.0


# Layer 3: Scientific Invariant & Policy Rejection Tests
def test_layer3_scientific_policy_invariants_and_non_destructive_branching(tmp_path):
    # PIM-5 must block deriving K_D from binary PPI scores
    with pytest.raises(PIMPolicyViolation):
        pim_suite.pim5_affinity_kinetics("EGFR", "GRB2", from_binary_ppi_score=True)

    # Taxonomy policy gate must block mislabeling co-expression as physical binary PPI
    with pytest.raises(ScientificPolicyError):
        policy_gate.validate_interaction_taxonomy(
            declared_category=InteractionCategory.PHYSICAL_BINARY_PPI.value,
            evidence_source="RNA_seq_coexpression",
            is_coexpression_only=True,
        )

    # Durable Section 13 L0-L4 Governance checks (isolated SQLite db)
    gov = ModelGovernanceRegistry(db_path=str(tmp_path / "gov_test.db"))
    # Uncalibrated model cannot be promoted to L3 or L4
    with pytest.raises(ValueError):
        gov.promote_maturity(
            "unified_bifm_fusion_v2",
            MaturityLevel.L4_PRODUCTION_RELEASED,
            approved_by="LeadReviewer",
            rationale="Attempt bypassing calibration check",
            evidence_tier="independent_empirical_validation",
            dataset_version="STRING_v12",
            benchmark_version="SCIV-15",
        )
    # Synthetic / prototype benchmark cannot promote any model to L2+ / L3+
    with pytest.raises(ValueError):
        gov.promote_maturity(
            "graphsage_string_v1",
            MaturityLevel.L3_INDEPENDENTLY_VALIDATED,
            approved_by="LeadReviewer",
            rationale="Attempt L3 promotion using synthetic benchmark",
            evidence_tier="prototype_engineering_benchmark",
            dataset_version="STRING_v12",
            benchmark_version="SCIV-15",
        )
    # Valid independent promotion -> SQLite persisted -> Rollback restores prior L2
    promo = gov.promote_maturity(
        "graphsage_string_v1",
        MaturityLevel.L3_INDEPENDENTLY_VALIDATED,
        approved_by="LeadReviewer",
        rationale="Independent human/mouse/yeast STRING replication verified",
        evidence_tier="independent_empirical_validation",
        dataset_version="STRING_v12_mouse_yeast",
        benchmark_version="SCIV-15_v1",
        checkpoint_sha256="verified_sha256_digest",
    )
    assert promo["new_maturity"] == "L3"
    gov_reloaded = ModelGovernanceRegistry(db_path=str(tmp_path / "gov_test.db"))
    assert [c["maturity_level"] for c in gov_reloaded.list_cards() if c["model_id"] == "graphsage_string_v1"][0] == "L3"
    rb = gov_reloaded.rollback_maturity("graphsage_string_v1", approved_by="ReleaseEng", rationale="Revert after audit")
    assert rb["restored_maturity"] == "L2"
    assert len(gov_reloaded.list_audit_events("graphsage_string_v1")) == 2

    # Non-destructive variant branching must preserve reference edges untouched
    before_count = len(ubkg_v2.edges)
    branch = ubkg_v2.branch_variant_interactome(
        protein="EGFR",
        variant_label="T790M",
        disrupted_partners=["GRB2"],
        gained_partners=["ERBB3"],
    )
    assert len(ubkg_v2.edges) == before_count
    assert branch["reference_edges_preserved"] is True
    assert branch["branch_id"].startswith("ubkg-branch-EGFR-T790M")

    # P0-08: Context vector encoding must be SHA-256 deterministic (independent of PYTHONHASHSEED)
    ctx_test = ContextRecord(tissue="Lung", treatment="Osimertinib", ptm_state="phosphorylated")
    v1 = unified_bifm._encode_context_vec(ctx_test)
    v2 = unified_bifm._encode_context_vec(ctx_test)
    assert v1 == v2 and 0.0 <= v1[0] <= 1.0

    # P0-10: Undirected physical or functional association edges must never enter causal SCM
    assert ("EGFR", "ERBB3") not in {
        (src, dst)
        for src, targets in cpie_engine.build_causal_scm()[1].items()
        for dst, _, _ in targets
    }


# Layer 4: Quantitative Benchmark & Exit-Gate Tests
def test_layer4_empirical_benchmarks():
    caie_res = caie_engine.benchmark_context_generalization()
    assert caie_res["passed"] is True
    assert caie_res["evidence_tier"] == "prototype_engineering_benchmark"
    assert caie_res["independent_biological_validation"] is False
    assert caie_res["caie_contextual_roc_auc"] > caie_res["static_prior_roc_auc"]

    cpie_res = cpie_engine.benchmark_heldout_perturbations()
    assert cpie_res["passed"] is True
    assert cpie_res["evidence_tier"] == "prototype_engineering_benchmark"
    assert cpie_res["directional_accuracy"] >= 0.9

    edale_res = edale_engine.benchmark_active_learning()
    assert edale_res["passed"] is True
    assert edale_res["evidence_tier"] == "prototype_engineering_benchmark"
    assert edale_res["edale_eig_per_cost"] > edale_res["random_baseline_eig_per_cost"]

    step_loss = unified_bifm.run_self_supervised_alignment_step(["EGFR", "GRB2", "BRAF", "MAP2K1"])
    assert step_loss["proteins_trained"] == 4
    bifm_res = unified_bifm.benchmark_cross_modal_transfer()
    assert bifm_res["passed"] is True
    assert bifm_res["evidence_tier"] == "prototype_engineering_benchmark"
    assert bifm_res["training_status"] == "untrained_architecture_prototype"
    assert "Preserve specialist GatedDualSAGE" in bifm_res["exit_gate_recommendation"]


# Layer 5: BIEL Provenance & Flagship Discovery Regression Tests
def test_layer5_abde_v2_human_approval_and_contract():
    synthesizer = ABDEV2DiscoverySynthesizer()
    result = synthesizer.investigate_flagship_question()
    assert result["requires_human_approval"] is True
    assert "protein_identity_and_sequence" in result
    assert "causal_downstream_effects" in result
    assert "proposed_discriminating_experiments" in result


# Layer 6: End-to-End FastAPI Platform v2 Tests
def test_layer6_platform_v2_endpoints_end_to_end():
    tax_resp = client.get("/api/v1/platform/taxonomy")
    assert tax_resp.status_code == 200
    assert len(tax_resp.json()["interaction_categories"]) == 12

    # Policy rejection over HTTP
    bad_kin = client.post(
        "/api/v1/platform/interaction/kinetics",
        json={"protein_a": "EGFR", "protein_b": "GRB2", "from_binary_ppi_score": True},
    )
    assert bad_kin.status_code == 400

    # Valid SPR kinetics over HTTP
    ok_kin = client.post(
        "/api/v1/platform/interaction/kinetics",
        json={
            "protein_a": "EGFR",
            "protein_b": "GRB2",
            "kon_per_M_s": 1.5e6,
            "koff_per_s": 0.012,
            "assay_source": "SPR_biacore",
        },
    )
    assert ok_kin.status_code == 200
    assert ok_kin.json()["K_D_nM"] > 0

    # BIEL Flagship investigation over HTTP with SHA-256 provenance verification
    flag_resp = client.post(
        "/api/v1/platform/discovery/flagship",
        json={
            "protein_symbol": "EGFR",
            "partner_symbol": "GRB2",
            "wildtype_aa": "T",
            "position": 790,
            "mutant_aa": "M",
            "tissue": "Lung",
            "cell_type": "epithelial",
            "treatment": "Osimertinib",
        },
    )
    assert flag_resp.status_code == 200
    artifact = flag_resp.json()
    assert artifact["workflow_name"] == "flagship_discovery"
    assert len(artifact["provenance"]["content_sha256"]) == 64
    assert artifact["payload"]["requires_human_approval"] is True

    # Master benchmark suite endpoint
    bench_resp = client.get("/api/v1/platform/benchmarks/master")
    assert bench_resp.status_code == 200
    assert bench_resp.json()["all_passed"] is True
    assert bench_resp.json()["evidence_tier"] == "prototype_engineering_benchmark"
    assert bench_resp.json()["independent_biological_validation"] is False


def test_layer7_p1_benchmark_registry_and_disjoint_splits():
    from benchmarks.split_policy import (
        BenchmarkManifest,
        load_benchmark_registry,
        normalize_protein_identity,
        partition_disjoint_pairs,
    )

    reg = load_benchmark_registry()
    for key in ("datasets", "tasks", "splits", "metrics", "baselines"):
        assert key in reg and len(reg[key]) > 0

    assert normalize_protein_identity("P00533-2") == "P00533"

    # P00533-1 and P00533-2 share canonical identity; MAPK1 and MAPK3 share PF00069 kinase family
    proteins = [
        {"id": "P00533-1", "sequence": "MRPSGTAGAALLALLAALCPASRALEEKKVCQGTSNKLTQLGTFEDHFLSLQRMFNNCEVVLGNLEITYVQRNYDLSFLK", "families": ["PF07714"]},
        {"id": "P00533-2", "sequence": "MRPSGTAGAALLALLAALCPASRALEEKKVCQGTSNKLTQLGTFEDHFLSLQRMFNNCEVVLGNLEITYVQRNYDLSFLK", "families": ["PF07714"]},
        {"id": "Q15303", "sequence": "MKPATGLWVWVSLLVAAGTVQPSDSQSVCAGTENKLSSLSDLEQQYRALRKYYENCEVVMGNLEITSIEHNRDLSFLRS", "families": ["PF07714"]},
        {"id": "P28482", "sequence": "MAAAAAAGAGPEMVRGQVFDVGPRYTNLSYIGEGAYGMVCSAYDNVNKVRVAIKKISPFEHQTYCQRTLREIKILLRFR", "families": ["PF00069"]},
        {"id": "P27361", "sequence": "MAAAAAQGGGGGEPRRTEGVGPGVPGEVEMVKGQPFDVGPRYTQLQYIGEGAYGMVSSAYDHVRKTRVAIKKISPFEHQ", "families": ["PF00069"]},
        {"id": "P04637", "sequence": "MEEPQSDPSVEPPLSQETFSDLWKLLPENNVLSPLPSQAMDDLMLSPDDIEQWFTEDPGPDEAPRMPEAAPPVAPAPAA", "families": ["PF00870"]},
        {"id": "Q00987", "sequence": "MCNTNMSVPTDGAVTTSQIPASEQETLVRPKPLLLKLLKSVGAQKDTYTMKEVLFYLGQYIMTKRLYDEKQQHIVYCSN", "families": ["PF02201"]},
    ]
    pairs = [
        ("P00533-1", "P00533-2", 1),
        ("P00533-1", "Q15303", 1),
        ("P28482", "P27361", 1),
        ("P04637", "Q00987", 1),
        ("P04637", "P28482", 0),
    ]
    split = partition_disjoint_pairs(pairs, proteins, test_fraction=0.35, seed=42)
    assert split["zero_entity_and_family_leakage"] is True
    manifest = BenchmarkManifest(
        benchmark_id="test_disjoint_split",
        benchmark_version="1.0.0",
        git_commit_sha="verified_at_run",
        dataset_versions={"string": "v12"},
        dataset_manifest_hashes={"string": "sha256_placeholder"},
        protein_identifier_mapping_version="UniProt_2026_12",
        split_definition="family_and_sequence_cluster_disjoint",
        homology_cluster_version="kmer4_pfam_v1",
        negative_sampling_policy="degree_matched_unobserved",
        model_id="graphsage_string_v1",
        model_checkpoint_hash="sha256",
        hyperparameters={"hidden": 128},
        random_seed=42,
        hardware_and_software_versions={"python": "3.12+"},
        metrics={"split_clusters": split["cluster_count"]},
    ).to_dict()
    assert len(manifest["manifest_sha256"]) == 64
