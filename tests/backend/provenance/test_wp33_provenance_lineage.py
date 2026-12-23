"""
WP-33: Model Training Provenance Tracker, Lineage Graph & Honest Historical Classification Tests.
"""

from __future__ import annotations

import json
import os
import tempfile

import pytest

from ai.bifm.canonical_registry import CANONICAL_MODELS_SPEC, build_canonical_registry_payload
from benchmarks.core.provenance_validator import (
    build_lineage_graph,
    validate_model_and_benchmark_lineage,
)
from training.provenance.tracker import (
    TrainingRunTracker,
    record_training_run,
    verify_training_run_record,
)


def test_wp33_training_run_tracker_emits_immutable_checksummed_record():
    with tempfile.TemporaryDirectory() as tmp:
        ckpt = os.path.join(tmp, "demo_model.pt")
        with open(ckpt, "wb") as f:
            f.write(b"dummy-weights-v1")

        with TrainingRunTracker(
            model_id="demo_model",
            model_version="1.0.0",
            architecture="DemoNet",
            checkpoint_path=ckpt,
            training_script="training/demo.py",
            dataset_manifest_paths=["datasets/manifests/string_v12_human_2000_manifest.json"],
            split_manifest_paths=["datasets/manifests/frozen_wp14_human_family_disjoint.json"],
            hyperparameters={"lr": 1e-3, "epochs": 10},
            seed=42,
            classification="fully_reproducible",
            run_id="demo_run_001",
            runs_dir=tmp,
        ) as tracker:
            tracker.metrics["auroc"] = 0.88

        run_path = os.path.join(tmp, "demo_run_001.json")
        assert os.path.exists(run_path)
        ver = verify_training_run_record(run_path)
        assert ver["valid"] is True and ver["classification"] == "fully_reproducible"

        with open(run_path, "r", encoding="utf-8") as f:
            rec = json.load(f)
        assert rec["checkpoint"]["sha256"]
        assert rec["config_sha256"]
        assert rec["dataset_manifest_sha256"]
        assert rec["split_manifest_sha256"]
        assert rec["software_versions"]["python"]
        assert "cpu_count" in rec["hardware_metadata"]

        # Tampering self-checksum MUST raise
        tampered = dict(rec)
        tampered["seed"] = 999
        tampered_path = os.path.join(tmp, "tampered_run.json")
        with open(tampered_path, "w", encoding="utf-8") as f:
            json.dump(tampered, f)
        with pytest.raises(AssertionError, match="run_record_sha256 mismatch"):
            verify_training_run_record(tampered_path)

        # Write-once enforcement
        with pytest.raises(FileExistsError):
            record_training_run(
                model_id="demo_model",
                model_version="1.0.0",
                architecture="DemoNet",
                checkpoint_path=ckpt,
                training_script="training/demo.py",
                dataset_manifest_paths=["datasets/manifests/string_v12_human_2000_manifest.json"],
                split_manifest_paths=["datasets/manifests/frozen_wp14_human_family_disjoint.json"],
                hyperparameters={"lr": 1e-3},
                seed=42,
                duration_seconds=1.0,
                run_id="demo_run_001",
                runs_dir=tmp,
            )


def test_wp33_canonical_registry_and_full_lineage_validation():
    payload = build_canonical_registry_payload()
    assert len(payload["models"]) == len(CANONICAL_MODELS_SPEC)
    for mid, mentry in payload["models"].items():
        assert mentry["checkpoint_exists"] is True, f"Missing checkpoint for {mid}"
        assert mentry["training_run_id"], f"Missing training_run_id for {mid}"
        assert mentry["provenance_classification"] in {
            "fully_reproducible",
            "reproducible_with_limitations",
        }
        assert mentry["training_commit_sha"] and mentry["training_commit_sha"] != "unrecorded_pre_wp33"

    res = validate_model_and_benchmark_lineage(require_no_unverified_models=True)
    assert res["valid"] is True
    assert res["edge_count"] > 0
    assert res["summary"]["models_by_classification"]["unavailable_or_unverified"] == 0

    graph = build_lineage_graph(output_path=None)
    assert graph["schema_version"] == "protea.lineage_graph.v1"
    assert len(graph["nodes"]["datasets"]) > 0
    assert len(graph["nodes"]["splits"]) > 0
    assert len(graph["nodes"]["training_runs"]) == len(CANONICAL_MODELS_SPEC)
    assert len(graph["nodes"]["checkpoints"]) == len(CANONICAL_MODELS_SPEC)
    assert len(graph["nodes"]["evaluations"]) >= 11
    # Verify legacy pre-WP15 reports are explicitly tagged as metrics_only_historical_result
    assert graph["benchmarks"]["phase2_pim1_benchmark"]["classification"] == "metrics_only_historical_result"
