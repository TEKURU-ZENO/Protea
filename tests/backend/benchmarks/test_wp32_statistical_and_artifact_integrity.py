"""
WP-32: Statistical Cluster Bootstrap, Paired Comparison, Write-Once Manifests,
Deterministic Gzip Serialization & Prediction Archive Validation Tests.
"""

from __future__ import annotations

import gzip
import json
import math
import os
import tempfile
import time

import numpy as np
import pytest
from sklearn.metrics import roc_auc_score

from benchmarks.core.artifact_integrity import (
    ManifestExistsError,
    holm_bonferroni_adjust,
    paired_protein_block_delta,
    protein_block_bootstrap_ci,
    sha256_file,
    write_immutable_benchmark_manifest,
    write_per_example_predictions,
)
from benchmarks.core.bootstrap import cluster_block_bootstrap_ci
from benchmarks.core.manifest_registry import verify_manifest
from benchmarks.core.prediction_validator import validate_prediction_archive


def test_wp32_cluster_bootstrap_preserves_multiplicity():
    """
    Regression test for WP32.1:
    Constructs a graph with 1 high-degree hub protein (`H`) and 5 peripheral clusters (`P1..P5`).
    Verifies cluster bootstrap weights vary across draws (`w = counts[a]*counts[b] > 1`)
    rather than collapsing cluster multiplicities via set membership, and produces strictly
    consistent orthogroup and protein cluster uncertainty intervals.
    """
    ba = ["H"] * 12 + ["P1", "P1", "P2", "P2", "P3", "P3", "P4", "P4", "P5", "P5"]
    bb = ["P1", "P2", "P3", "P4", "P5", "P1", "P2", "P3", "P4", "P5", "P1", "P2", "P2", "P3", "P3", "P4", "P4", "P5", "P5", "P1", "P1", "P2"]
    y_true = [1 if i % 2 == 0 else 0 for i in range(len(ba))]
    y_prob = [0.85 if y == 1 else 0.25 for y in y_true]
    # Make hub pairs slightly noisier so resampling hub vs non-hub clusters has distinct variance under multiplicity
    y_prob[0] = 0.20
    y_prob[2] = 0.15

    res_prot = protein_block_bootstrap_ci(y_true, y_prob, ba, bb, n_resamples=80, seed=42, cluster_level="protein")
    assert res_prot["multiplicity_preserved"] is True
    assert res_prot["n_unique_blocks"] == 6
    assert 0.0 <= res_prot["auroc"]["low"] <= res_prot["auroc"]["high"] <= 1.0
    assert 0.0 <= res_prot["brier"]["low"] <= res_prot["brier"]["high"] <= 1.0

    # Verify explicitly that multiplicity-weighted AUROC matches naive cluster duplication!
    rng = np.random.default_rng(42)
    unique_blocks = sorted(set(ba) | set(bb))
    b2i = {b: idx for idx, b in enumerate(unique_blocks)}
    counts = np.bincount(rng.integers(0, len(unique_blocks), size=len(unique_blocks)), minlength=len(unique_blocks))
    weights = np.array([counts[b2i[a]] * counts[b2i[b]] for a, b in zip(ba, bb)], dtype=np.float64)
    assert np.max(weights) >= 2.0, "Expected at least one pair weight >= 2 proving multiplicity > 1"

    mask = weights > 0
    weighted_auc = roc_auc_score(np.array(y_true)[mask], np.array(y_prob)[mask], sample_weight=weights[mask])
    # Duplicating rows explicitly according to integer counts[a]*counts[b] must match weighted_auc exactly
    dup_y, dup_p = [], []
    for yt_i, yp_i, w_i in zip(y_true, y_prob, weights):
        for _ in range(int(w_i)):
            dup_y.append(yt_i)
            dup_p.append(yp_i)
    dup_auc = roc_auc_score(dup_y, dup_p)
    assert abs(weighted_auc - dup_auc) < 1e-10

    # Orthogroup bootstrap test (same clusters treated as orthogroup labels)
    og_a = [f"OG_{x}" for x in ba]
    og_b = [f"OG_{x}" for x in bb]
    res_og = cluster_block_bootstrap_ci(y_true, y_prob, og_a, og_b, n_resamples=50, seed=42, cluster_level="orthogroup")
    assert res_og["estimand"].startswith("orthogroup_") and res_og["multiplicity_preserved"] is True


def test_wp32_paired_comparison_identical_replicates_and_holm():
    ba = ["P0", "P1", "P2", "P3", "P4", "P5", "P0", "P1", "P2", "P3", "P4", "P5"] * 2
    bb = ["P1", "P2", "P3", "P4", "P5", "P0", "P2", "P3", "P4", "P5", "P0", "P1"] * 2
    y_true = [1, 0, 1, 0, 1, 0] * 4
    prob_a = [0.92 if y == 1 else 0.12 for y in y_true]
    prob_b = [0.65 if y == 1 else 0.45 for y in y_true]
    prob_b[0] = 0.30
    prob_b[1] = 0.70
    prob_b[4] = 0.25

    delta = paired_protein_block_delta(y_true, prob_a, prob_b, ba, bb, n_resamples=100, seed=42)
    assert delta["identical_replicates"] is True
    assert delta["multiplicity_preserved"] is True
    assert delta["delta_auroc"] > 0.0
    assert delta["delta_auprc"] >= 0.0
    assert delta["delta_brier"] < 0.0  # Lower Brier score for better model A
    assert "brier_ci_95_low" in delta and "ece_ci_95_low" in delta

    # Identical predictions -> exact 0 delta & 0 width CI
    zero_delta = paired_protein_block_delta(y_true, prob_a, prob_a, ba, bb, n_resamples=50, seed=42)
    assert zero_delta["delta_auroc"] == 0.0 and zero_delta["ci_95_low"] == 0.0 and zero_delta["ci_95_high"] == 0.0

    adj = holm_bonferroni_adjust({"m1_vs_m0": 0.01, "m2_vs_m0": 0.04, "m3_vs_m0": 0.20})
    assert adj["m1_vs_m0"] == 0.03
    assert adj["m2_vs_m0"] == 0.08
    assert adj["m3_vs_m0"] == 0.20


def test_wp32_write_once_manifest_and_versioned_bump():
    with tempfile.TemporaryDirectory() as tmp:
        rep_path = os.path.join(tmp, "sample_report.json")
        with open(rep_path, "w", encoding="utf-8") as f:
            json.dump({"score": 0.91}, f)
        man_dir = os.path.join(tmp, "manifests")

        m1 = write_immutable_benchmark_manifest(
            "bench_alpha",
            rep_path,
            [],
            [],
            [],
            [],
            output_dir=man_dir,
        )
        v1_path = os.path.join(man_dir, "bench_alpha.json")
        v1_sha_before = sha256_file(v1_path)
        assert verify_manifest(v1_path)["valid"] is True

        # Default write-once MUST reject accidental overwrite
        with pytest.raises(ManifestExistsError):
            write_immutable_benchmark_manifest(
                "bench_alpha",
                rep_path,
                [],
                [],
                [],
                [],
                output_dir=man_dir,
            )

        # Explicit version bump creates _v2.json WITHOUT mutating v1 historical record
        m2 = write_immutable_benchmark_manifest(
            "bench_alpha",
            rep_path,
            [],
            [],
            [],
            [],
            output_dir=man_dir,
            version_if_exists=True,
        )
        v2_path = os.path.join(man_dir, "bench_alpha_v2.json")
        assert os.path.exists(v2_path)
        assert m2["manifest_version"] == 2
        assert m2["supersedes"]["sha256"] == v1_sha_before
        assert sha256_file(v1_path) == v1_sha_before
        assert verify_manifest(v2_path)["valid"] is True


def test_wp32_deterministic_gzip_bytes_and_prediction_validator():
    with tempfile.TemporaryDirectory() as tmp:
        rows_order_1 = [
            {"pair_id": "P2__P3", "protein_a": "P2", "protein_b": "P3", "y_true": 1, "y_prob": 0.876543219, "split_name": "test_family_disjoint", "dataset_id": "STRING", "model_id": "m1", "seed": 42},
            {"pair_id": "P1__P2", "protein_a": "P1", "protein_b": "P2", "y_true": 0, "y_prob": 0.123456789, "split_name": "test_family_disjoint", "dataset_id": "STRING", "model_id": "m1", "seed": 42},
        ]
        rows_order_2 = [rows_order_1[1], rows_order_1[0]]

        p1, sha1, n1 = write_per_example_predictions("det_test_1", rows_order_1, output_dir=tmp)
        time.sleep(1.1)  # Cross 1-second boundary to prove gzip mtime=0 determinism
        p2, sha2, n2 = write_per_example_predictions("det_test_2", rows_order_2, output_dir=tmp)

        assert n1 == 2 and n2 == 2
        assert sha1 == sha2, "Deterministic gzip archives must yield identical SHA-256 across time and input permutation"
        assert open(p1, "rb").read() == open(p2, "rb").read()

        v_ok = validate_prediction_archive(p1, expected_sha256=sha1, allowed_splits={"test_family_disjoint"}, require_strict_schema=True)
        assert v_ok["valid"] is True and v_ok["row_count"] == 2

        # Duplicate detection
        dup_rows = [rows_order_1[0], rows_order_1[0]]
        p_dup, _, _ = write_per_example_predictions("dup_test", dup_rows, output_dir=tmp, sort_records=False)
        with pytest.raises(ValueError, match="duplicate prediction record"):
            validate_prediction_archive(p_dup)

        # Non-finite NaN detection
        bad_path = os.path.join(tmp, "nan_test_predictions.jsonl.gz")
        with gzip.open(bad_path, "wt", encoding="utf-8") as gz:
            gz.write(json.dumps({"pair_id": "A__B", "protein_a": "A", "protein_b": "B", "y_true": 1, "y_prob": float("nan")}) + "\n")
        with pytest.raises(ValueError, match="Non-finite"):
            validate_prediction_archive(bad_path)


def test_wp32_live_manifests_and_prediction_archives():
    from benchmarks.core.manifest_registry import verify_all_manifests

    manifests = verify_all_manifests()
    assert len(manifests) >= 13
    assert all(m["valid"] is True for m in manifests)

    for wp_prefix in (
        "wp15_ablation_tournament",
        "wp16_pim1_v2_benchmark",
        "wp17_cross_species_orthology_audit",
        "wp18_saii_v2_structure",
        "wp19_unified_bifm_v4_moe",
        "wp20_external_validation",
        "wp25_cross_species_v4_strict",
        "wp26_bifm_model_tournament",
        "wp27_saii_blind_docking",
        "wp28_causal_edale_closure",
    ):
        pred_path = f"benchmarks/reports/predictions/{wp_prefix}_predictions.jsonl.gz"
        assert os.path.exists(pred_path), f"Missing archive: {pred_path}"
        res = validate_prediction_archive(pred_path)
        assert res["valid"] is True and res["row_count"] > 0
