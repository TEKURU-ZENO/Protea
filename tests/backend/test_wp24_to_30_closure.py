"""
WP-30: Final Audit & Closure Integrity Verification Suite (WP-24 through WP-29).

Verifies:
  1. Canonical registry has 12 models, 12 unique checkpoint SHAs (zero collisions),
     populated split/dataset/commit provenance, and matching model cards.
  2. EDALE chronological alignment and 4-prefix invariance hold across WP-04 & WP-28.
  3. WP-25..WP-28 benchmark reports, immutable SHA manifests, and per-example gzipped
     prediction files exist and pass exact cryptographic SHA-256 checks.
  4. WP-26/WP-27/WP-28 contain their required scientific separation protocols.
"""

from __future__ import annotations

import gzip
import json
import os

from benchmarks.core.artifact_integrity import sha256_file, validate_registry_integrity


def test_wp24_canonical_registry_zero_collisions():
    res = validate_registry_integrity()
    assert res["valid"] is True, res
    assert res["model_count"] == 12, res
    assert res["unique_checkpoint_shas"] == 12, res
    assert res["zero_collisions"] is True, res

    with open("models/registry.json", "r", encoding="utf-8") as f:
        reg = json.load(f)
    for mid, entry in reg["models"].items():
        assert entry.get("dataset_manifest_sha256"), f"{mid} missing dataset_manifest_sha256"
        assert entry.get("training_commit_sha"), f"{mid} missing training_commit_sha"
        assert os.path.exists(entry["checkpoint_path"]), f"{mid} missing checkpoint"


def test_wp25_to_28_immutable_manifests_and_predictions():
    required_manifests = [
        "wp15_ablation_tournament",
        "wp16_pim1_v2_benchmark",
        "wp17_cross_species_orthology_audit",
        "wp18_saii_v2_structure",
        "wp19_unified_bifm_v4_moe",
        "wp20_external_validation",
        "wp21_causal_edale_v2",
        "wp25_cross_species_v4_strict",
        "wp26_bifm_model_tournament",
        "wp27_saii_blind_docking",
        "wp28_causal_edale_closure",
    ]
    for name in required_manifests:
        m_path = os.path.join("benchmarks", "reports", "manifests", f"{name}.json")
        assert os.path.exists(m_path), f"Missing immutable manifest: {m_path}"
        with open(m_path, "r", encoding="utf-8") as mf:
            manifest = json.load(mf)
        rep = manifest["report"]
        assert os.path.exists(rep["path"]), rep["path"]
        assert sha256_file(rep["path"]) == rep["sha256"], f"Report hash mismatch for {name}"
        for pred in manifest["predictions"]:
            assert os.path.exists(pred["path"]), pred["path"]
            assert sha256_file(pred["path"]) == pred["sha256"], f"Prediction hash mismatch for {name}"
            with gzip.open(pred["path"], "rt", encoding="utf-8") as gf:
                first_line = gf.readline().strip()
                assert first_line and json.loads(first_line), f"Empty prediction file {pred['path']}"


def test_wp25_cross_species_strict_and_3rd_species():
    with open("benchmarks/reports/wp25_cross_species_v4_strict.json", "r", encoding="utf-8") as f:
        r25 = json.load(f)
    for sp in ("mouse_10090", "yeast_4932", "fly_7227"):
        assert sp in r25["species"], f"Missing species {sp}"
        sp_d = r25["species"][sp]
        assert "full_species_cohort" in sp_d
        assert "strict_orthogroup_and_homology_disjoint" in sp_d
        assert "unified_bifm_v4_seq_only" in sp_d["strict_orthogroup_and_homology_disjoint"]
        assert "evolutionary_strata" in sp_d


def test_wp26_tournament_and_wp27_blind_docking_separation():
    with open("benchmarks/reports/wp26_bifm_model_tournament.json", "r", encoding="utf-8") as f:
        r26 = json.load(f)
    h = r26["human_family_disjoint_tournament"]
    assert "wp15_triple_seq_dom_ctx_mlp" in h
    assert "wp26_v4_evidence_gated_moe" in h
    assert "graph_coldstart_vs_observed_neighborhood" in r26
    assert "external_calibration_split_validation" in r26

    with open("benchmarks/reports/wp27_saii_blind_docking.json", "r", encoding="utf-8") as f:
        r27 = json.load(f)
    assert r27["heldout_complexes_count"] == 5
    assert r27["poses_per_complex"] == 180
    assert "Zero Bound Coordinates" in r27["title"]


def test_wp28_edale_strict_alignment_and_causal_closure():
    with open("benchmarks/reports/wp04_cse_edale_validation.json", "r", encoding="utf-8") as f:
        r04 = json.load(f)["manifest"]["metrics"]["phase9_edale_historical_discovery_replay"]
    assert r04["strict_probe_observation_alignment"] is True
    assert r04["future_perturbation_invariant"] is True
    assert all(r04["future_prefix_invariance"].values())

    with open("benchmarks/reports/wp28_causal_edale_closure.json", "r", encoding="utf-8") as f:
        r28 = json.load(f)
    ed = r28["edale_closure"]["fixed_event_ordered_replay"]
    assert ed["strict_probe_observation_alignment"] is True
    assert all(ed["future_prefix_invariance"].values())
    assert "skempi_v1_to_v2_prospective_split" in r28["edale_closure"]

    cp = r28["cpie_b_closure"]
    assert cp["double_disjoint_drug_and_target"]["gradient_boosting"]["auroc"] > 0.75
    assert cp["cell_line_disjoint"]["gradient_boosting"]["auroc"] > 0.75

    cse = r28["cse_biomd49_sasagawa"]
    assert cse["sbml_species_count"] == 99 and cse["sbml_reaction_count"] == 150
    assert cse["beats_persistence_heldout"] is True
