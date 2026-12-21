"""
WP-14 to WP-23 Artifact, Frozen Split, Checkpoint & Registry Verification Suite.
"""

from __future__ import annotations

import json
import os

from ai.bifm.canonical_registry import CANONICAL_MODELS_SPEC


def test_wp14_frozen_splits_and_ed_prefix_invariance():
    with open("datasets/manifests/frozen_wp14_human_family_disjoint.json", "r", encoding="utf-8") as f:
        hf = json.load(f)
    assert len(hf["train_nodes"]) == 1377
    assert len(hf["val_nodes"]) == 267
    assert len(hf["test_nodes"]) == 356
    assert hf["split_sha256"]

    with open("benchmarks/reports/wp04_cse_edale_validation.json", "r", encoding="utf-8") as f:
        wp04 = json.load(f)
    metrics_wp04 = wp04.get("manifest", {}).get("metrics", wp04)
    invar = metrics_wp04["phase9_edale_historical_discovery_replay"]["future_prefix_invariance"]
    assert all(invar.get(f"prefix_round_{k}") is True for k in range(1, 5))


def test_wp15_to_wp21_reports_and_checkpoints_exist():
    expected_reports = [
        "benchmarks/reports/wp15_ablation_tournament.json",
        "benchmarks/reports/wp16_pim1_v2_benchmark.json",
        "benchmarks/reports/wp17_cross_species_orthology_audit.json",
        "benchmarks/reports/wp18_saii_v2_structure.json",
        "benchmarks/reports/wp19_unified_bifm_v4_moe.json",
        "benchmarks/reports/wp20_external_validation.json",
        "benchmarks/reports/wp21_causal_edale_v2.json",
    ]
    for rp in expected_reports:
        assert os.path.exists(rp), f"Missing report: {rp}"

    for ck in [
        "models/checkpoints/pim1_v2_ensemble.pt",
        "models/checkpoints/saii_v2_egnn.pt",
        "models/checkpoints/unified_bifm_v4.pt",
    ]:
        assert os.path.exists(ck), f"Missing checkpoint: {ck}"

    with open("models/registry.json", "r", encoding="utf-8") as f:
        reg = json.load(f)
    reg_ids = set(reg["models"].keys())
    assert set(CANONICAL_MODELS_SPEC.keys()).issubset(reg_ids)
    assert {"unified_bifm_v4", "pim1_v2_ensemble", "saii_v2_egnn"}.issubset(reg_ids)
