"""
WP-24 / WP-32: Research Artifact Integrity, Deterministic Gzip Predictions,
Write-Once Benchmark Manifests & Multiplicity-Preserving Block Bootstrap.
"""

from __future__ import annotations

import gzip
import hashlib
import json
import math
import os
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

from benchmarks.core.bootstrap import (
    cluster_block_bootstrap_ci,
    holm_bonferroni_adjust,
    paired_cluster_bootstrap_delta,
)
from benchmarks.core.manifest_registry import (
    ManifestExistsError,
    compute_sha256,
    write_immutable_manifest,
)

SERIALIZATION_VERSION = "protea.prediction_archive.v1"


def sha256_file(path: str) -> Optional[str]:
    return compute_sha256(path)


def _normalize_value(val: Any) -> Any:
    if isinstance(val, float):
        if not math.isfinite(val):
            raise ValueError(f"Non-finite float cannot be deterministically serialized: {val!r}")
        # Fixed precision avoids cross-platform decimal repr drift while retaining 1e-8 resolution
        return float(f"{val:.8g}") if abs(val) < 1e-4 and val != 0.0 else round(val, 8)
    if isinstance(val, dict):
        return {str(k): _normalize_value(v) for k, v in val.items()}
    if isinstance(val, (list, tuple)):
        return [_normalize_value(x) for x in val]
    return val


def _record_sort_key(r: Dict[str, Any]) -> Tuple[str, str, str, str]:
    ex = str(r.get("example_id") or r.get("pair_id") or r.get("complex_id") or r.get("bound_id") or r.get("time_s") or "")
    sp = str(r.get("split_name") or r.get("split") or "")
    mid = str(r.get("model_id") or r.get("task") or "")
    sd = str(r.get("seed", ""))
    return (sp, mid, sd, ex)


def write_per_example_predictions(
    report_name: str,
    records: Iterable[Dict[str, Any]],
    output_dir: str = "benchmarks/reports/predictions",
    sort_records: bool = True,
) -> Tuple[str, str, int]:
    """
    Writes deterministic gzipped JSONL per-example predictions (`mtime=0`, empty filename
    in gzip header, sorted JSON keys, normalized floats, LF line endings) and returns
    `(output_path, sha256_hex, row_count)`.
    """
    os.makedirs(output_dir, exist_ok=True)
    out_path = os.path.join(output_dir, f"{report_name}_predictions.jsonl.gz").replace("\\", "/")
    tmp_path = f"{out_path}.tmp"

    normalized: List[Dict[str, Any]] = []
    for row in records:
        norm_row = _normalize_value(dict(row))
        norm_row.setdefault("serialization_version", SERIALIZATION_VERSION)
        normalized.append(norm_row)

    if sort_records:
        normalized.sort(key=_record_sort_key)

    with open(tmp_path, "wb") as raw_f:
        with gzip.GzipFile(filename="", mode="wb", compresslevel=6, fileobj=raw_f, mtime=0) as gz:
            for norm_row in normalized:
                line = (json.dumps(norm_row, sort_keys=True, separators=(",", ":")) + "\n").encode("utf-8")
                gz.write(line)

    os.replace(tmp_path, out_path)
    return out_path, sha256_file(out_path) or "", len(normalized)


def write_immutable_benchmark_manifest(
    report_name: str,
    report_path: str,
    prediction_paths: List[str],
    split_manifest_paths: List[str],
    checkpoint_paths: List[str],
    dataset_manifest_paths: List[str],
    extra_metadata: Optional[Dict[str, Any]] = None,
    output_dir: str = "benchmarks/reports/manifests",
    allow_overwrite: bool = False,
    version_if_exists: bool = False,
    dataset_ids: Optional[List[str]] = None,
    split_ids: Optional[List[str]] = None,
) -> Dict[str, Any]:
    return write_immutable_manifest(
        report_name=report_name,
        report_path=report_path,
        prediction_paths=prediction_paths,
        split_manifest_paths=split_manifest_paths,
        checkpoint_paths=checkpoint_paths,
        dataset_manifest_paths=dataset_manifest_paths,
        extra_metadata=extra_metadata,
        output_dir=output_dir,
        allow_overwrite=allow_overwrite,
        version_if_exists=version_if_exists,
        dataset_ids=dataset_ids,
        split_ids=split_ids,
    )


def protein_block_bootstrap_ci(
    y_true: Sequence[int],
    y_prob: Sequence[float],
    blocks_a: Sequence[str],
    blocks_b: Optional[Sequence[str]] = None,
    n_resamples: int = 300,
    seed: int = 42,
    cluster_level: str = "protein",
) -> Dict[str, Any]:
    """Multiplicity-preserving protein/orthogroup cluster bootstrap confidence intervals."""
    return cluster_block_bootstrap_ci(
        y_true=y_true,
        y_prob=y_prob,
        blocks_a=blocks_a,
        blocks_b=blocks_b,
        n_resamples=n_resamples,
        seed=seed,
        cluster_level=cluster_level,
    )


def paired_protein_block_delta(
    y_true: Sequence[int],
    prob_a: Sequence[float],
    prob_b: Sequence[float],
    blocks_a: Sequence[str],
    blocks_b: Optional[Sequence[str]] = None,
    n_resamples: int = 300,
    seed: int = 42,
    cluster_level: str = "protein",
) -> Dict[str, Any]:
    """Paired multiplicity-preserving cluster bootstrap delta using identical replicates."""
    return paired_cluster_bootstrap_delta(
        y_true=y_true,
        prob_a=prob_a,
        prob_b=prob_b,
        blocks_a=blocks_a,
        blocks_b=blocks_b,
        n_resamples=n_resamples,
        seed=seed,
        cluster_level=cluster_level,
    )


def validate_registry_integrity(
    registry_path: str = "models/registry.json",
    cards_dir: str = "models/model_cards",
) -> Dict[str, Any]:
    """
    Validates model registry checkpoint existence, SHA-256 uniqueness, metadata completeness,
    and model card consistency. Supports explicit historical metrics-only entries marked
    `checkpoint_available=False` (WP-33).
    """
    with open(registry_path, "r", encoding="utf-8") as f:
        reg = json.load(f)

    models = reg.get("models", {})
    seen_shas: Dict[str, str] = {}
    seen_paths: Dict[str, str] = {}
    errors: List[str] = []
    historical_only: List[str] = []

    for mid, entry in models.items():
        if entry.get("checkpoint_available") is False or entry.get("lineage_status") == "metrics_only_historical_result":
            historical_only.append(mid)
            continue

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
        raise AssertionError("Registry Integrity Failed:\n  - " + "\n  - ".join(errors))

    return {
        "valid": True,
        "model_count": len(models),
        "unique_checkpoint_shas": len(seen_shas),
        "historical_metrics_only_count": len(historical_only),
        "zero_collisions": True,
    }


__all__ = [
    "ManifestExistsError",
    "SERIALIZATION_VERSION",
    "holm_bonferroni_adjust",
    "paired_protein_block_delta",
    "protein_block_bootstrap_ci",
    "sha256_file",
    "validate_registry_integrity",
    "write_immutable_benchmark_manifest",
    "write_per_example_predictions",
]
