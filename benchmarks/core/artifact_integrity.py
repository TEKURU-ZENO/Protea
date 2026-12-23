"""
WP-24: Research Artifact Integrity, Per-Example Predictions, Benchmark Manifests & Block Bootstrap.

Provides:
  1. Per-example gzipped JSONL prediction export (`benchmarks/reports/predictions/`) with
     stable protein/pair IDs, split membership, model & checkpoint SHAs, seeds,
     calibration outputs, negative sampling policy, and provenance metadata.
  2. Immutable SHA-256 benchmark manifests (`benchmarks/reports/manifests/`).
  3. Protein-block & orthogroup-block bootstrap confidence intervals (`protein_block_bootstrap_ci`)
     and paired block bootstrap comparison (`paired_protein_block_delta`).
  4. Automated zero-collision registry & checkpoint integrity validator (`validate_registry_integrity`).
"""

from __future__ import annotations

import datetime
import gzip
import hashlib
import json
import os
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score


def sha256_file(path: str) -> Optional[str]:
    if not path or not os.path.exists(path):
        return None
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def write_per_example_predictions(
    report_name: str,
    records: Iterable[Dict[str, Any]],
    output_dir: str = "benchmarks/reports/predictions",
) -> Tuple[str, str, int]:
    """
    Writes deterministic gzipped JSONL per-example predictions and returns
    (output_path, sha256_hex, row_count).
    """
    os.makedirs(output_dir, exist_ok=True)
    out_path = os.path.join(output_dir, f"{report_name}_predictions.jsonl.gz").replace("\\", "/")
    tmp_path = f"{out_path}.tmp"
    count = 0
    with gzip.open(tmp_path, "wt", encoding="utf-8", compresslevel=6) as gz:
        for row in records:
            gz.write(json.dumps(row, sort_keys=True) + "\n")
            count += 1
    os.replace(tmp_path, out_path)
    return out_path, sha256_file(out_path) or "", count


def write_immutable_benchmark_manifest(
    report_name: str,
    report_path: str,
    prediction_paths: List[str],
    split_manifest_paths: List[str],
    checkpoint_paths: List[str],
    dataset_manifest_paths: List[str],
    extra_metadata: Optional[Dict[str, Any]] = None,
    output_dir: str = "benchmarks/reports/manifests",
) -> Dict[str, Any]:
    os.makedirs(output_dir, exist_ok=True)
    report_norm = report_path.replace("\\", "/")
    manifest = {
        "schema_version": "protea.benchmark_manifest.v1",
        "benchmark_id": report_name,
        "recorded_at_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "report": {"path": report_norm, "sha256": sha256_file(report_norm)},
        "predictions": [{"path": p.replace("\\", "/"), "sha256": sha256_file(p)} for p in prediction_paths],
        "splits": [{"path": p.replace("\\", "/"), "sha256": sha256_file(p)} for p in split_manifest_paths],
        "checkpoints": [{"path": p.replace("\\", "/"), "sha256": sha256_file(p)} for p in checkpoint_paths],
        "datasets": [{"path": p.replace("\\", "/"), "sha256": sha256_file(p)} for p in dataset_manifest_paths],
        "metadata": extra_metadata or {},
    }
    out_path = os.path.join(output_dir, f"{report_name}.json")
    with open(out_path, "w", encoding="utf-8", newline="\n") as f:
        f.write(json.dumps(manifest, indent=2) + "\n")
    return manifest


def protein_block_bootstrap_ci(
    y_true: Sequence[int],
    y_prob: Sequence[float],
    blocks_a: Sequence[str],
    blocks_b: Sequence[str],
    n_resamples: int = 300,
    seed: int = 42,
) -> Dict[str, Dict[str, float]]:
    """
    Cluster/block bootstrap resampling proteins (or orthogroups) with replacement rather than
    independent edge rows, preserving hub-node correlation uncertainty.
    A pair i is included in a resample whenever BOTH blocks_a[i] and blocks_b[i] survive
    (weighted by multiplicity, or once per sampled block pair).
    """
    yt = np.asarray(y_true, dtype=np.int64)
    yp = np.asarray(y_prob, dtype=np.float64)
    ba = list(blocks_a)
    bb = list(blocks_b)
    unique_blocks = sorted(set(ba) | set(bb))
    if len(unique_blocks) < 4 or len(yt) < 10:
        return {"auroc": {"low": 0.5, "high": 0.5}, "auprc": {"low": 0.5, "high": 0.5}}

    block_to_idx: Dict[str, List[int]] = {b: [] for b in unique_blocks}
    for i, (a, b) in enumerate(zip(ba, bb)):
        block_to_idx[a].append(i)
        if b != a:
            block_to_idx[b].append(i)

    rng = np.random.default_rng(seed)
    n_b = len(unique_blocks)
    aurocs, auprcs = [], []
    for _ in range(n_resamples):
        sampled = rng.integers(0, n_b, size=n_b)
        sampled_set = set(unique_blocks[k] for k in sampled)
        idx = [i for i, (a, b) in enumerate(zip(ba, bb)) if a in sampled_set and b in sampled_set]
        if len(idx) < 20:
            continue
        ys = yt[idx]
        if len(np.unique(ys)) < 2:
            continue
        ps = yp[idx]
        aurocs.append(float(roc_auc_score(ys, ps)))
        auprcs.append(float(average_precision_score(ys, ps)))

    if not aurocs:
        auc = float(roc_auc_score(yt, yp)) if len(np.unique(yt)) >= 2 else 0.5
        ap = float(average_precision_score(yt, yp)) if len(np.unique(yt)) >= 2 else 0.5
        return {"auroc": {"low": round(auc, 4), "high": round(auc, 4)}, "auprc": {"low": round(ap, 4), "high": round(ap, 4)}}

    return {
        "auroc": {"low": round(float(np.percentile(aurocs, 2.5)), 4), "high": round(float(np.percentile(aurocs, 97.5)), 4)},
        "auprc": {"low": round(float(np.percentile(auprcs, 2.5)), 4), "high": round(float(np.percentile(auprcs, 97.5)), 4)},
        "n_unique_blocks": len(unique_blocks),
    }


def paired_protein_block_delta(
    y_true: Sequence[int],
    prob_a: Sequence[float],
    prob_b: Sequence[float],
    blocks_a: Sequence[str],
    blocks_b: Sequence[str],
    n_resamples: int = 300,
    seed: int = 42,
) -> Dict[str, Any]:
    """Paired protein/orthogroup-block bootstrap delta AUROC(A) - AUROC(B)."""
    yt = np.asarray(y_true, dtype=np.int64)
    pa = np.asarray(prob_a, dtype=np.float64)
    pb = np.asarray(prob_b, dtype=np.float64)
    ba = list(blocks_a)
    bb = list(blocks_b)
    unique_blocks = sorted(set(ba) | set(bb))
    obs = float(roc_auc_score(yt, pa) - roc_auc_score(yt, pb))
    rng = np.random.default_rng(seed)
    n_b = len(unique_blocks)
    deltas = []
    for _ in range(n_resamples):
        sampled = rng.integers(0, n_b, size=n_b)
        s_set = {unique_blocks[k] for k in sampled}
        idx = [i for i, (a, b) in enumerate(zip(ba, bb)) if a in s_set and b in s_set]
        if len(idx) < 20 or len(np.unique(yt[idx])) < 2:
            continue
        deltas.append(float(roc_auc_score(yt[idx], pa[idx]) - roc_auc_score(yt[idx], pb[idx])))
    if not deltas:
        return {"delta_auroc": round(obs, 4), "ci_95_low": round(obs, 4), "ci_95_high": round(obs, 4), "p_approx": 1.0}
    arr = np.asarray(deltas, dtype=np.float64)
    p_non = float(np.mean(arr <= 0.0)) if obs >= 0 else float(np.mean(arr >= 0.0))
    return {
        "delta_auroc": round(obs, 4),
        "ci_95_low": round(float(np.percentile(arr, 2.5)), 4),
        "ci_95_high": round(float(np.percentile(arr, 97.5)), 4),
        "one_sided_p_approx": round(min(1.0, max(1e-4, p_non)), 4),
        "n_unique_blocks": n_b,
    }


def validate_registry_integrity(
    registry_path: str = "models/registry.json",
    cards_dir: str = "models/model_cards",
) -> Dict[str, Any]:
    """
    WP-24 strict artifact integrity validator:
      - Verifies every model checkpoint exists and live SHA-256 matches registry & model card.
      - Fails immediately if ANY two distinct model_ids resolve to the same checkpoint SHA-256 or path.
      - Verifies split_manifest_sha256, dataset_manifest_sha256, and training_commit_sha are populated.
    """
    with open(registry_path, "r", encoding="utf-8") as f:
        reg = json.load(f)

    models = reg.get("models", {})
    seen_shas: Dict[str, str] = {}
    seen_paths: Dict[str, str] = {}
    errors: List[str] = []

    for mid, entry in models.items():
        cpath = entry.get("checkpoint_path")
        csha = entry.get("checkpoint_sha256")
        if not cpath or not os.path.exists(cpath):
            errors.append(f"{mid}: missing checkpoint file {cpath}")
            continue
        live_sha = sha256_file(cpath)
        if live_sha != csha:
            errors.append(f"{mid}: checkpoint_sha256 mismatch (recorded={csha}, live={live_sha})")
        if live_sha in seen_shas:
            errors.append(f"{mid}: checkpoint_sha256 collision with {seen_shas[live_sha]} ({live_sha})")
        seen_shas[live_sha] = mid
        norm_p = os.path.normpath(cpath)
        if norm_p in seen_paths:
            errors.append(f"{mid}: checkpoint_path collision with {seen_paths[norm_p]} ({norm_p})")
        seen_paths[norm_p] = mid

        for req_meta in ("split_manifest_sha256", "dataset_manifest_sha256", "training_commit_sha"):
            if not entry.get(req_meta):
                errors.append(f"{mid}: missing {req_meta} in registry")

        card_path = os.path.join(cards_dir, f"{mid}.json")
        if not os.path.exists(card_path):
            errors.append(f"{mid}: missing model card {card_path}")
        else:
            with open(card_path, "r", encoding="utf-8") as cf:
                card = json.load(cf)
            if card.get("checkpoint_sha256") != live_sha:
                errors.append(f"{mid}: model card checkpoint_sha256 mismatch")

    if errors:
        raise AssertionError("WP-24 Registry Integrity Failed:\n  - " + "\n  - ".join(errors))

    return {
        "valid": True,
        "model_count": len(models),
        "unique_checkpoint_shas": len(seen_shas),
        "zero_collisions": True,
    }
