"""
WP-33: End-to-End Machine-Readable Lineage Graph & Provenance Validator.

Traces and verifies complete scientific lineage across:
  Dataset -> Split -> Training Run -> Checkpoint -> Evaluation -> Report -> Release

Classifies every model and benchmark explicitly into one of four levels:
  - fully_reproducible
  - reproducible_with_limitations
  - metrics_only_historical_result
  - unavailable_or_unverified
"""

from __future__ import annotations

import datetime
import glob
import json
import os
from typing import Any, Dict, List, Optional, Tuple

from benchmarks.core.manifest_registry import compute_sha256, verify_manifest
from benchmarks.core.prediction_validator import validate_prediction_archive
from training.provenance.tracker import PROVENANCE_CLASSIFICATIONS, verify_training_run_record

HISTORICAL_LEGACY_REPORTS = (
    "phase2_pim1_benchmark",
    "phase3_4_pim_advanced",
    "phase5_6_7_caie_sbi_cpie",
    "phase11_unified_bifm_validation",
    "wp04_cse_edale_validation",
    "wp06_biel_governance_release_audit",
    "wp08_independent_biological_validation",
    "wp09_causal_and_experimental_validation",
)


def load_training_runs(runs_dir: str = "models/provenance/runs") -> Dict[str, List[Dict[str, Any]]]:
    """Loads and validates all run records grouped by `model_id`."""
    by_model: Dict[str, List[Dict[str, Any]]] = {}
    if not os.path.isdir(runs_dir):
        return by_model
    for path in sorted(glob.glob(os.path.join(runs_dir, "*.json"))):
        verify_training_run_record(path)
        with open(path, "r", encoding="utf-8") as f:
            rec = json.load(f)
        rec["_file_path"] = path.replace("\\", "/")
        by_model.setdefault(rec["model_id"], []).append(rec)
    for recs in by_model.values():
        recs.sort(key=lambda r: r.get("recorded_at_utc", ""))
    return by_model


def _latest_manifests_by_benchmark(manifests_dir: str = "benchmarks/reports/manifests") -> Dict[str, Dict[str, Any]]:
    latest: Dict[str, Dict[str, Any]] = {}
    if not os.path.isdir(manifests_dir):
        return latest
    for path in sorted(glob.glob(os.path.join(manifests_dir, "*.json"))):
        verify_manifest(path)
        with open(path, "r", encoding="utf-8") as f:
            m = json.load(f)
        m["_manifest_path"] = path.replace("\\", "/")
        bid = m["benchmark_id"]
        ver = int(m.get("manifest_version", 1))
        if bid not in latest or ver >= int(latest[bid].get("manifest_version", 1)):
            latest[bid] = m
    return latest


def build_lineage_graph(
    registry_path: str = "models/registry.json",
    runs_dir: str = "models/provenance/runs",
    manifests_dir: str = "benchmarks/reports/manifests",
    release_tag: str = "protea-v2.0.0-l2-rc1",
    output_path: Optional[str] = "models/provenance/lineage_graph.json",
) -> Dict[str, Any]:
    """
    Constructs the complete machine-readable lineage graph connecting:
      datasets -> splits -> training_runs -> checkpoints -> evaluations -> releases
    """
    with open(registry_path, "r", encoding="utf-8") as f:
        registry = json.load(f)

    runs_by_model = load_training_runs(runs_dir)
    manifests_by_bid = _latest_manifests_by_benchmark(manifests_dir)

    nodes: Dict[str, List[Dict[str, Any]]] = {
        "datasets": [],
        "splits": [],
        "training_runs": [],
        "checkpoints": [],
        "evaluations": [],
        "releases": [
            {
                "id": f"release:{release_tag}",
                "release_tag": release_tag,
                "maturity_level": "L2",
                "generated_at_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
            }
        ],
    }
    edges: List[Dict[str, str]] = []
    seen_nodes: set[str] = {f"release:{release_tag}"}

    def _add_node(bucket: str, node_id: str, payload: Dict[str, Any]) -> None:
        if node_id not in seen_nodes:
            seen_nodes.add(node_id)
            nodes[bucket].append({"id": node_id, **payload})

    model_lineage: Dict[str, Dict[str, Any]] = {}
    for mid, mentry in sorted(registry.get("models", {}).items()):
        ckpt_path = mentry.get("checkpoint_path", "")
        ckpt_sha = compute_sha256(ckpt_path) if ckpt_path and os.path.exists(ckpt_path) else None
        recorded_sha = mentry.get("checkpoint_sha256")
        sha_matches = ckpt_sha is not None and ckpt_sha == recorded_sha

        ckpt_node_id = f"checkpoint:{mid}"
        _add_node(
            "checkpoints",
            ckpt_node_id,
            {
                "model_id": mid,
                "path": ckpt_path,
                "sha256": ckpt_sha,
                "registry_sha256": recorded_sha,
                "sha_matches": sha_matches,
            },
        )

        # Match latest run for this checkpoint SHA (or model_id)
        model_runs = runs_by_model.get(mid, [])
        matched_run: Optional[Dict[str, Any]] = None
        for r in reversed(model_runs):
            if r.get("checkpoint", {}).get("sha256") == ckpt_sha:
                matched_run = r
                break
        if matched_run is None and model_runs:
            matched_run = model_runs[-1]

        if not ckpt_sha or not sha_matches:
            classification = "unavailable_or_unverified"
        elif matched_run is not None:
            classification = matched_run["classification"]
        else:
            classification = "unavailable_or_unverified"

        if matched_run is not None:
            run_id = matched_run["run_id"]
            run_node_id = f"run:{run_id}"
            _add_node(
                "training_runs",
                run_node_id,
                {
                    "run_id": run_id,
                    "model_id": mid,
                    "training_commit_sha": matched_run.get("training_commit_sha"),
                    "training_script": matched_run.get("training_script"),
                    "config_sha256": matched_run.get("config_sha256"),
                    "seed": matched_run.get("seed"),
                    "classification": classification,
                    "record_path": matched_run.get("_file_path"),
                },
            )
            edges.append({"from": run_node_id, "to": ckpt_node_id, "relation": "produced_checkpoint"})

            for ds in matched_run.get("datasets", []):
                ds_id = f"dataset:{ds['path']}"
                _add_node("datasets", ds_id, {"path": ds["path"], "sha256": ds.get("sha256")})
                edges.append({"from": ds_id, "to": run_node_id, "relation": "fed_training_run"})
            for sp in matched_run.get("splits", []):
                sp_id = f"split:{sp['path']}"
                _add_node("splits", sp_id, {"path": sp["path"], "sha256": sp.get("sha256")})
                edges.append({"from": sp_id, "to": run_node_id, "relation": "split_for_training_run"})

        model_lineage[mid] = {
            "model_id": mid,
            "classification": classification,
            "checkpoint_sha256": ckpt_sha,
            "training_run_id": matched_run["run_id"] if matched_run else None,
            "training_commit_sha": matched_run.get("training_commit_sha") if matched_run else None,
            "config_sha256": matched_run.get("config_sha256") if matched_run else None,
        }
        edges.append({"from": ckpt_node_id, "to": f"release:{release_tag}", "relation": "registered_in_release"})

    benchmark_lineage: Dict[str, Dict[str, Any]] = {}
    for bid, manifest in sorted(manifests_by_bid.items()):
        eval_node_id = f"evaluation:{bid}_v{manifest.get('manifest_version', 1)}"
        preds = manifest.get("predictions", [])
        pred_valid = False
        pred_rows = 0
        if preds:
            pred_res = validate_prediction_archive(preds[0]["path"], expected_sha256=preds[0].get("sha256"))
            pred_valid = bool(pred_res.get("valid"))
            pred_rows = int(pred_res.get("row_count", 0))

        ckpt_refs = manifest.get("checkpoints", [])
        if pred_valid and (ckpt_refs or bid.startswith("wp")):
            b_class = "fully_reproducible"
        elif bid.startswith("wp"):
            b_class = "reproducible_with_limitations"
        else:
            b_class = "metrics_only_historical_result"

        _add_node(
            "evaluations",
            eval_node_id,
            {
                "benchmark_id": bid,
                "manifest_version": int(manifest.get("manifest_version", 1)),
                "manifest_path": manifest.get("_manifest_path"),
                "report_path": manifest.get("report", {}).get("path"),
                "report_sha256": manifest.get("report", {}).get("sha256"),
                "prediction_rows": pred_rows,
                "prediction_valid": pred_valid,
                "classification": b_class,
            },
        )
        for ck in ckpt_refs:
            # Link by matching checkpoint path to registered model
            ck_path = ck.get("path", "")
            for mid, mentry in registry.get("models", {}).items():
                if mentry.get("checkpoint_path") == ck_path:
                    edges.append({"from": f"checkpoint:{mid}", "to": eval_node_id, "relation": "evaluated_in"})
        for ds in manifest.get("datasets", []):
            ds_id = f"dataset:{ds['path']}"
            _add_node("datasets", ds_id, {"path": ds["path"], "sha256": ds.get("sha256")})
            edges.append({"from": ds_id, "to": eval_node_id, "relation": "evaluated_dataset"})
        for sp in manifest.get("splits", []):
            sp_id = f"split:{sp['path']}"
            _add_node("splits", sp_id, {"path": sp["path"], "sha256": sp.get("sha256")})
            edges.append({"from": sp_id, "to": eval_node_id, "relation": "evaluated_split"})
        edges.append({"from": eval_node_id, "to": f"release:{release_tag}", "relation": "supports_release"})

        benchmark_lineage[bid] = {
            "benchmark_id": bid,
            "manifest_version": int(manifest.get("manifest_version", 1)),
            "classification": b_class,
            "prediction_valid": pred_valid,
            "prediction_rows": pred_rows,
        }

    # Explicitly catalog legacy historical reports that lack v2 manifests
    for leg in HISTORICAL_LEGACY_REPORTS:
        if leg not in benchmark_lineage:
            rep_path = f"benchmarks/reports/{leg}.json"
            benchmark_lineage[leg] = {
                "benchmark_id": leg,
                "manifest_version": 0,
                "classification": "metrics_only_historical_result" if os.path.exists(rep_path) else "unavailable_or_unverified",
                "prediction_valid": False,
                "prediction_rows": 0,
            }

    graph = {
        "schema_version": "protea.lineage_graph.v1",
        "release_tag": release_tag,
        "generated_at_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "nodes": nodes,
        "edges": edges,
        "summary": {
            "total_registered_models": len(model_lineage),
            "models_by_classification": {
                cls: sum(1 for v in model_lineage.values() if v["classification"] == cls)
                for cls in sorted(PROVENANCE_CLASSIFICATIONS)
            },
            "benchmarks_by_classification": {
                cls: sum(1 for v in benchmark_lineage.values() if v["classification"] == cls)
                for cls in sorted(PROVENANCE_CLASSIFICATIONS)
            },
        },
        "models": model_lineage,
        "benchmarks": benchmark_lineage,
    }

    if output_path:
        os.makedirs(os.path.dirname(output_path), exist_ok=True)
        tmp = f"{output_path}.tmp"
        with open(tmp, "w", encoding="utf-8", newline="\n") as f:
            f.write(json.dumps(graph, indent=2) + "\n")
        os.replace(tmp, output_path)

    return graph


def validate_model_and_benchmark_lineage(
    registry_path: str = "models/registry.json",
    runs_dir: str = "models/provenance/runs",
    manifests_dir: str = "benchmarks/reports/manifests",
    require_no_unverified_models: bool = True,
) -> Dict[str, Any]:
    """Validates complete provenance lineage; raises AssertionError on any broken link."""
    graph = build_lineage_graph(
        registry_path=registry_path,
        runs_dir=runs_dir,
        manifests_dir=manifests_dir,
        output_path="models/provenance/lineage_graph.json",
    )
    errors: List[str] = []

    seen_ckpt_shas: Dict[str, str] = {}
    for ckpt in graph["nodes"]["checkpoints"]:
        if not ckpt.get("sha_matches"):
            errors.append(f"Checkpoint SHA mismatch or missing for model '{ckpt['model_id']}'")
        sha = ckpt.get("sha256")
        if sha:
            if sha in seen_ckpt_shas:
                errors.append(
                    f"Checkpoint SHA collision between '{ckpt['model_id']}' and '{seen_ckpt_shas[sha]}'"
                )
            seen_ckpt_shas[sha] = ckpt["model_id"]

    if require_no_unverified_models:
        for mid, info in graph["models"].items():
            if info["classification"] == "unavailable_or_unverified":
                errors.append(f"Registered model '{mid}' has unverified or missing provenance")

    if errors:
        raise AssertionError("Lineage validation failed:\n  - " + "\n  - ".join(errors))

    return {
        "valid": True,
        "summary": graph["summary"],
        "edge_count": len(graph["edges"]),
    }
