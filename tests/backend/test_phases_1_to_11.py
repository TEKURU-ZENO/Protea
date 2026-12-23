"""
PROTEA Phases 1–11 End-to-End Scientific & Engineering Verification Suite
Tests:
  - Phase 1: Reproducible dataset manifests, alignment clustering, zero leakage, calibration, bootstrap CIs
  - Phase 2: Trained PIM-1 SiamesePairESM2 & CrossAttention checkpoints + benchmark report
  - Phase 3-4: Real 3D coordinate geometry (DockQ/iRMSD/H-bonds/clashes), PIM-5 K_D & PIM-7 Rewiring checkpoints
  - Phase 5-7: Trained CAIE v2, SBI temporal state-space, CPIE counterfactual symmetry
  - Phase 8-10: MAPK parameter identifiability, EDALE temporal replay, BIEL Workflows A-F
  - Phase 11: Trained UnifiedBIFMv1 checkpoint, InfoNCE retrieval, missing-modality dropout & L2 governance
"""

import json
import os

from ai.bifm.governance import ModelGovernanceRegistry
from ai.cellular_simulation.validation.v2_suite import cse_v2
from ai.experimental_design.engine import edale_engine
from ai.protein_interaction.pim1_models import pim1_siamese_inference
from ai.protein_interaction.pim_suite import pim_suite
from ai.structure_intelligence.engine import saii_engine
from ai.structure_intelligence.geometry import compute_interface_geometry, evaluate_complex_dockq
from benchmarks.core.bootstrap import bootstrap_binary_ci
from benchmarks.core.calibration import apply_temperature_scaling, fit_temperature_scaling
from benchmarks.core.dataset_loader import dataset_loader
from benchmarks.core.leakage_auditor import audit_split_integrity
from benchmarks.core.metrics import expected_calibration_error
from benchmarks.core.negative_sampling import sample_partition_negatives
from benchmarks.core.split_policy import aligned_sequence_identity, split_interactome_disjoint
from packages.biological_contracts import MaturityLevel
from services.api.biological_execution import execution_orchestrator


def test_phase1_alignment_split_and_manifests(tmp_path):
    ident_same, cov_same = aligned_sequence_identity("MKTAYIAKQRQISFVKSHFSRQ", "MKTAYIAKQRQISFVKSHFSRQ")
    assert ident_same == 1.0 and cov_same == 1.0

    bundle = dataset_loader.load_species_interactome(9606)
    m = dataset_loader.write_immutable_dataset_manifest(bundle, output_dir=str(tmp_path))
    assert len(m["file_sha256"]) == 64

    sp = split_interactome_disjoint(
        bundle.positive_edges[:1500],
        bundle.proteins,
        bundle.sequences,
        mode="sequence_cluster_disjoint",
        seed=42,
    )
    audit = audit_split_integrity(sp, bundle.proteins)
    assert audit["leakage_free"] is True

    negs = sample_partition_negatives(sp["test_edges"], set(bundle.positive_edges), list(sp["test_nodes"]), seed=42)
    assert negs["policy"] == "degree_matched_hard"

    temp = fit_temperature_scaling([2.0, -2.0, 1.5, -1.5], [1, 0, 1, 0])
    probs = apply_temperature_scaling([2.0, -2.0, 1.5, -1.5], temp)
    assert expected_calibration_error([1, 0, 1, 0], probs) >= 0.0
    ci = bootstrap_binary_ci([1, 0, 1, 0, 1, 0], [0.9, 0.1, 0.8, 0.2, 0.7, 0.3], n_resamples=50)
    assert ci["auroc"]["low"] <= ci["auroc"]["high"]


def test_phase2_pim1_trained_checkpoint_and_report():
    assert pim1_siamese_inference.ensure_loaded() is True
    p1 = pim_suite.pim1_sequence_interaction("BRAF", "MAP2K1")
    assert p1["siamese_esm2_calibrated_probability"] is not None
    assert 0.0 < p1["siamese_esm2_calibrated_probability"] < 1.0

    report_path = "benchmarks/reports/phase2_pim1_benchmark.json"
    assert os.path.exists(report_path)
    with open(report_path, "r", encoding="utf-8") as f:
        rep = json.load(f)
    m = rep["manifest"]["metrics"]["sequence_cluster_disjoint_hard_negatives"]
    assert m["siamese_pair_esm2"]["auroc"] > m["logistic_biochem_24d"]["auroc"]


def test_phase3_4_real_coordinate_geometry_and_biophysical_reports():
    ref_pdb = "\n".join(
        [
            "ATOM      1  CA  ARG A   2      11.200  10.500  10.200  1.00 93.00           C",
            "ATOM      2  NH1 ARG A   2      14.500  10.200  10.000  1.00 91.00           N",
            "ATOM      3  CA  GLU B   1      17.100  10.300  10.150  1.00 92.00           C",
            "ATOM      4  N   GLU B   1      17.200  10.200  10.100  1.00 92.00           N",
            "ATOM      5  OE1 GLU B   1      17.300  10.400  10.200  1.00 91.00           O",
        ]
    )
    geom = compute_interface_geometry(ref_pdb)
    assert geom["coordinate_geometry_available"] is True
    assert geom["hydrogen_bond_count"] >= 1
    assert geom["salt_bridge_count"] >= 1

    dockq_self = evaluate_complex_dockq(ref_pdb, ref_pdb)
    assert dockq_self["DockQ"] > 0.99

    saii_out = saii_engine.evaluate_interface_compatibility("EGFR", "GRB2", complex_pdb=ref_pdb)
    assert saii_out["coordinate_geometry"]["coordinate_geometry_available"] is True
    assert saii_out["inference_methodology"] == "real_3d_coordinate_contact_geometry"

    # Without PDB coordinates, SAII never fabricates geometry
    saii_no_pdb = saii_engine.evaluate_interface_compatibility("EGFR", "GRB2")
    assert saii_no_pdb["coordinate_geometry"]["coordinate_geometry_available"] is False

    assert os.path.exists("models/checkpoints/pim5_affinity_v1.pt")
    assert os.path.exists("models/checkpoints/pim7_rewiring_v1.pt")
    rep_p34 = "benchmarks/reports/phase3_4_pim_advanced.json"
    assert os.path.exists(rep_p34)
    with open(rep_p34, "r", encoding="utf-8") as f:
        m34 = json.load(f)["manifest"]["metrics"]
    assert m34["saii_pim3_3d_geometry"]["crystal_complexes_evaluated"] == 16
    assert m34["pim4_complex_assembly"]["shared_subunits_between_train_and_test"] == 0
    assert m34["pim5_and_pim7"]["skempi2_cohort_summary"]["valid_included_rows"] >= 6000
    assert m34["pim5_and_pim7"]["skempi2_cohort_summary"]["test_pdbs"] >= 50


def test_phase5_to_9_models_identifiability_and_edale_replay():
    assert os.path.exists("models/checkpoints/caie_context_mlp_v2.pt")
    assert os.path.exists("models/checkpoints/sbi_temporal_v1.pt")
    rep_p57 = "benchmarks/reports/phase5_6_7_caie_sbi_cpie.json"
    assert os.path.exists(rep_p57)
    with open(rep_p57, "r", encoding="utf-8") as f:
        m57 = json.load(f)["manifest"]["metrics"]
    assert m57["phase5_caie_context_interactome"]["heldout_test_tissue_count"] >= 10
    assert "biomodels_BIOMD0000000010_kholodenko" in m57["phase6_sbi_temporal_dynamics"]
    assert m57["phase7_cpie_causal_perturbations"]["source"] == "SIGNOR_3_Human_Causal_9606"
    assert m57["phase7_cpie_causal_perturbations"]["counterfactual_antisymmetry_verified"] is True

    ident = cse_v2.estimate_and_audit_identifiability(true_kf_multiplier=0.75)
    assert ident["locally_identifiable"] is True
    assert abs(ident["estimated_kf_multiplier"] - 0.75) < 0.05
    assert ident["heldout_timepoints_rmse"] < 0.05

    replay = edale_engine.retrospective_discovery_replay(true_hypothesis_idx=0, max_rounds=4)
    assert replay["edale_beats_random_posterior"] is True
    assert replay["edale_cost_adjusted_eig"]["final_true_posterior"] > 0.80

    wp04_rep = "benchmarks/reports/wp04_cse_edale_validation.json"
    assert os.path.exists(wp04_rep)
    with open(wp04_rep, "r", encoding="utf-8") as f:
        m04 = json.load(f)["manifest"]["metrics"]
    assert m04["phase8_cse_biomodels_identifiability"]["multi_parameter_fisher_audit"]["jointly_identifiable"] is True
    assert m04["phase9_edale_historical_discovery_replay"]["episodes_evaluated"] >= 10
    assert m04["phase9_edale_historical_discovery_replay"]["edale_beats_random_eig_per_cost"] is True


def test_phase10_workflows_a_to_f_and_phase11_unified_bifm(tmp_path):
    wf_names = {w["workflow_name"] for w in execution_orchestrator.list_workflows()}
    for required in (
        "protein_to_interactome",
        "structure_to_mechanism",
        "mutation_to_interaction_rewiring",
        "context_to_dynamic_interactome",
        "perturbation_to_mechanism",
        "hypothesis_to_experiment",
    ):
        assert required in wf_names

    art_b = execution_orchestrator.run_sync(
        "structure_to_mechanism", {"protein_a": "EGFR", "protein_b": "GRB2"}
    )
    assert art_b.workflow_name == "structure_to_mechanism"
    assert len(art_b.provenance.content_sha256) == 64

    art_d = execution_orchestrator.run_sync(
        "context_to_dynamic_interactome", {"tissue": "Lung", "treatment": "Osimertinib"}
    )
    assert art_d.workflow_name == "context_to_dynamic_interactome"

    # Phase 11 trained Unified BIFM artifacts & governance registration
    assert os.path.exists("models/checkpoints/unified_bifm_v1.pt")
    assert os.path.exists("models/model_cards/unified_bifm_v1.json")
    report_p11 = "benchmarks/reports/phase11_unified_bifm_validation.json"
    assert os.path.exists(report_p11)
    with open(report_p11, "r", encoding="utf-8") as f:
        p11 = json.load(f)["manifest"]["metrics"]
    assert p11["split_audit"]["leakage_free"] is True
    assert p11["split_audit"]["zero_test_graph_leakage_verified"] is True
    assert p11["split_audit"]["non_train_node_edge_degree_in_msg_passing"] == 0
    assert (
        p11["unified_bifm_v1_multimodal"]["auroc"]
        > p11["baselines_on_identical_family_disjoint_split"]["train_only_inductive_gated_dual_sage"]["auroc"]
    )
    assert (
        p11["heldout_cross_modal_retrieval"]["recall_at_10"]
        > p11["heldout_cross_modal_retrieval"]["random_recall_at_10_chance"] * 4.0
    )

    gov = ModelGovernanceRegistry(db_path=str(tmp_path / "gov_p11.db"))
    card_ids = {c["model_id"] for c in gov.list_cards()}
    assert {"graphsage_string_v1", "pim1_siamese_esm2_v1", "caie_context_mlp_v2", "unified_bifm_v1"} <= card_ids

    # WP-06 governance hardening & real 4G0N PDB crystal replay
    import gzip
    import pytest

    with pytest.raises(ValueError):
        gov.promote_maturity(
            "unified_bifm_v1",
            MaturityLevel.L3_INDEPENDENTLY_VALIDATED,
            approved_by="anonymous",
            rationale="Unauthenticated reviewer attempt",
            evidence_tier="leakage_free_external_multimodal_benchmark",
            dataset_version="STRING_v12",
            benchmark_version="wp05_v2",
        )
    gov.promote_maturity(
        "unified_bifm_v1",
        MaturityLevel.L3_INDEPENDENTLY_VALIDATED,
        approved_by="Dr.A.Researcher",
        rationale="Verified WP-05 leakage-free audit",
        evidence_tier="leakage_free_external_multimodal_benchmark",
        dataset_version="STRING_v12",
        benchmark_version="wp05_v2",
    )
    gov.rollback_maturity("unified_bifm_v1", approved_by="ReleaseEng.B", rationale="Verify tamper chain")
    assert gov.verify_audit_chain()["chain_intact"] is True

    with gzip.open("datasets/raw/pdb/4G0N.pdb.gz", "rt", encoding="latin1") as pf:
        art_real_pdb = execution_orchestrator.run_sync(
            "structure_to_mechanism",
            {"protein_a": "HRAS", "protein_b": "RAF1", "complex_pdb": pf.read()},
        )
    assert art_real_pdb.payload["structural_interface"]["coordinate_geometry"]["residue_contact_count"] > 0

    wp06_rep = "benchmarks/reports/wp06_biel_governance_release_audit.json"
    assert os.path.exists(wp06_rep)

    from benchmarks.core.manifest_registry import verify_all_manifests
    from benchmarks.core.provenance_validator import validate_model_and_benchmark_lineage

    manifests = verify_all_manifests()
    assert len(manifests) >= 13 and all(m["valid"] is True for m in manifests)
    lineage_res = validate_model_and_benchmark_lineage(require_no_unverified_models=True)
    assert lineage_res["valid"] is True
