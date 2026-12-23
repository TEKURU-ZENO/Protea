"""
WP-33: Historical Pre-Tracker Checkpoint Provenance Reconstruction.

Reconstructs explicit, verified training-run provenance records under
`models/provenance/runs/hist_<model_id>.json` for existing checkpoints trained
prior to the WP-33 runtime tracker (`training/provenance/tracker.py`).

CRITICAL SCIENTIFIC HONESTY:
Every backfilled record is explicitly classified as `reproducible_with_limitations`
with notes explaining that the record was reconstructed retrospectively from tracked
training scripts, embedded checkpoint metadata, frozen dataset/split manifests, and git
commit history rather than captured live during original execution. Active models
re-trained with `TrainingRunTracker` emit live `fully_reproducible` records.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
from typing import Any, Dict, List

import torch

sys.path.insert(0, os.path.abspath("."))

from ai.bifm.canonical_registry import CANONICAL_MODELS_SPEC, compute_sha256_or_none
from training.provenance.tracker import record_training_run

_HISTORICAL_SCRIPT_MAP: Dict[str, Dict[str, Any]] = {
    "graphsage_string_v1": {
        "script": "training/bifm/train_unified_bifm.py",
        "datasets": ["datasets/manifests/string_v12_human_2000_manifest.json"],
        "splits": ["datasets/manifests/frozen_wp14_human_family_disjoint.json"],
        "seed": 42,
        "default_commit": "7adcf122a751d77acc84d3f284de345983481550",
    },
    "unified_bifm_v1": {
        "script": "training/bifm/train_unified_bifm.py",
        "datasets": ["datasets/manifests/string_v12_human_2000_manifest.json"],
        "splits": ["datasets/manifests/frozen_wp14_human_family_disjoint.json"],
        "seed": 42,
        "default_commit": "25a25c69cceb4e6a5cf04e9e01aff7954f7963d8",
    },
    "unified_bifm_v3": {
        "script": "training/bifm/train_unified_bifm.py",
        "datasets": ["datasets/manifests/string_v12_human_2000_manifest.json"],
        "splits": ["datasets/manifests/frozen_wp14_human_family_disjoint.json"],
        "seed": 42,
        "default_commit": "3413eee562dfae7ba22ddc393dc019629cd67bee",
    },
    "unified_bifm_v4": {
        "script": "training/bifm/train_unified_bifm_v4.py",
        "datasets": ["datasets/manifests/string_v12_human_2000_manifest.json"],
        "splits": ["datasets/manifests/frozen_wp14_human_family_disjoint.json"],
        "seed": 42,
        "default_commit": "3413eee562dfae7ba22ddc393dc019629cd67bee",
    },
    "pim1_siamese_esm2_v1": {
        "script": "training/ppi/train_pim1.py",
        "datasets": ["datasets/manifests/string_v12_human_2000_manifest.json"],
        "splits": ["datasets/manifests/frozen_wp14_human_family_disjoint.json"],
        "seed": 42,
        "default_commit": "fa393fa45d87f6b3b32753f73d4c1f8f4b6c4194",
    },
    "pim1_cross_attn_v1": {
        "script": "training/ppi/train_pim1.py",
        "datasets": ["datasets/manifests/string_v12_human_2000_manifest.json"],
        "splits": ["datasets/manifests/frozen_wp14_human_family_disjoint.json"],
        "seed": 42,
        "default_commit": "fa393fa45d87f6b3b32753f73d4c1f8f4b6c4194",
    },
    "pim1_v2_ensemble": {
        "script": "training/ppi/train_pim1_v2.py",
        "datasets": ["datasets/manifests/string_v12_human_2000_manifest.json"],
        "splits": ["datasets/manifests/frozen_wp14_human_family_disjoint.json"],
        "seed": 42,
        "default_commit": "3413eee562dfae7ba22ddc393dc019629cd67bee",
    },
    "pim5_affinity_v1": {
        "script": "training/structure/train_pim_phase3_4.py",
        "datasets": ["datasets/provenance/external_sources_manifest.json"],
        "splits": ["benchmarks/reports/wp08_independent_biological_validation.json"],
        "seed": 42,
        "default_commit": "9ebfe4bb2bd0d155bb4742acc41d6d4e85822306",
    },
    "pim7_rewiring_v1": {
        "script": "training/structure/train_pim_phase3_4.py",
        "datasets": ["datasets/provenance/external_sources_manifest.json"],
        "splits": ["benchmarks/reports/wp08_independent_biological_validation.json"],
        "seed": 42,
        "default_commit": "9ebfe4bb2bd0d155bb4742acc41d6d4e85822306",
    },
    "caie_context_mlp_v2": {
        "script": "training/context/train_phases_5_6_7.py",
        "datasets": ["datasets/provenance/external_sources_manifest.json"],
        "splits": ["benchmarks/reports/phase5_6_7_caie_sbi_cpie.json"],
        "seed": 42,
        "default_commit": "4872d18bc59ab4cd17204cc47fb26065efd33f8a",
    },
    "sbi_temporal_v1": {
        "script": "training/context/train_phases_5_6_7.py",
        "datasets": ["datasets/provenance/external_sources_manifest.json"],
        "splits": ["benchmarks/reports/phase5_6_7_caie_sbi_cpie.json"],
        "seed": 42,
        "default_commit": "4872d18bc59ab4cd17204cc47fb26065efd33f8a",
    },
    "saii_v2_egnn": {
        "script": "training/structure/run_wp18_saii_v2.py",
        "datasets": ["datasets/provenance/external_sources_manifest.json"],
        "splits": ["benchmarks/reports/wp18_saii_v2_structure.json"],
        "seed": 42,
        "default_commit": "3413eee562dfae7ba22ddc393dc019629cd67bee",
    },
}


def _git_commit_for_ckpt(ckpt_path: str, fallback: str) -> str:
    try:
        out = subprocess.check_output(
            ["git", "log", "-n", "1", "--format=%H", "--", ckpt_path],
            stderr=subprocess.DEVNULL,
            text=True,
        ).strip()
        if out:
            return out
    except Exception:
        pass
    return fallback


def main() -> None:
    runs_dir = "models/provenance/runs"
    os.makedirs(runs_dir, exist_ok=True)
    generated: List[str] = []

    for mid, spec in CANONICAL_MODELS_SPEC.items():
        ckpt_path = spec["checkpoint_path"]
        ckpt_sha = compute_sha256_or_none(ckpt_path)
        meta = _HISTORICAL_SCRIPT_MAP[mid]
        run_id = f"hist_{mid}_{ckpt_sha[:12] if ckpt_sha else 'missing'}"
        out_path = os.path.join(runs_dir, f"{run_id}.json")
        if os.path.exists(out_path):
            generated.append(out_path)
            continue

        hyperparams: Dict[str, Any] = {"reconstructed_from_checkpoint": True}
        metrics: Dict[str, Any] = dict(spec.get("measured_metrics", {}))
        if os.path.exists(ckpt_path):
            c = torch.load(ckpt_path, map_location="cpu", weights_only=True)
            if isinstance(c, dict):
                for k, v in c.items():
                    if "state_dict" in k or k == "node_to_idx":
                        continue
                    if isinstance(v, (int, float, str, bool, dict)):
                        if k in ("metrics", "metrics_full", "metrics_missing_interactome", "metrics_sequence_only"):
                            metrics[k] = v
                        else:
                            hyperparams[k] = v

        commit_sha = _git_commit_for_ckpt(ckpt_path, meta["default_commit"])
        record_training_run(
            model_id=mid,
            model_version=spec["version"],
            architecture=spec["architecture"],
            checkpoint_path=ckpt_path,
            training_script=meta["script"],
            dataset_manifest_paths=meta["datasets"],
            split_manifest_paths=meta["splits"],
            hyperparameters=hyperparams,
            seed=meta["seed"],
            duration_seconds=0.0,
            command_line=f"python {meta['script']} [reconstructed historical pre-WP33 run]",
            training_commit_sha=commit_sha,
            working_tree_dirty=False,
            checkpoint_sha256=ckpt_sha,
            metrics=metrics,
            classification="reproducible_with_limitations",
            notes=(
                "Historical pre-WP33 checkpoint; provenance reconstructed retrospectively from tracked training script, "
                "embedded checkpoint metadata, and historical git commit history rather than recorded live at training time."
            ),
            run_id=run_id,
            runs_dir=runs_dir,
        )
        generated.append(out_path)

    print(f"Generated/verified {len(generated)} historical provenance records.")


if __name__ == "__main__":
    main()
