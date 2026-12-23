"""
WP-32: Write-Once Immutable Benchmark Manifest Registry & Cryptographic Verification.

Guarantees:
  - Rejects accidental overwrite of an existing manifest (`ManifestExistsError`) unless an explicit
    versioned replacement (`version_if_exists=True`) is requested, which preserves the historical
    manifest untouched and emits `<report_name>_v2.json` (`_v3.json`, ...) with back-links.
  - Atomic creation via temporary file + `os.replace`.
  - Records `schema_version`, `created_at_utc`, dataset IDs, split IDs, file SHA-256 checksums,
    and a canonical self-checksum `manifest_content_sha256`.
"""

from __future__ import annotations

import datetime
import glob
import hashlib
import json
import os
from typing import Any, Dict, List, Optional


class ManifestExistsError(FileExistsError):
    """Raised when attempting to overwrite an immutable historical benchmark manifest."""


def compute_sha256(path: str) -> Optional[str]:
    if not path or not os.path.exists(path):
        return None
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def _canonical_hash(obj: Any) -> str:
    payload = json.dumps(obj, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def write_immutable_manifest(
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
    os.makedirs(output_dir, exist_ok=True)
    target_path = os.path.join(output_dir, f"{report_name}.json").replace("\\", "/")
    supersedes_manifest: Optional[str] = None
    supersedes_sha256: Optional[str] = None
    manifest_version = 1

    if os.path.exists(target_path) and not allow_overwrite:
        if not version_if_exists:
            raise ManifestExistsError(
                f"Immutable manifest already exists at '{target_path}'. "
                "Refusing overwrite; pass version_if_exists=True to create a new versioned manifest."
            )
        prev_target = target_path
        manifest_version = 2
        while os.path.exists(os.path.join(output_dir, f"{report_name}_v{manifest_version}.json")):
            prev_target = os.path.join(output_dir, f"{report_name}_v{manifest_version}.json").replace("\\", "/")
            manifest_version += 1
        supersedes_manifest = prev_target
        supersedes_sha256 = compute_sha256(prev_target)
        target_path = os.path.join(output_dir, f"{report_name}_v{manifest_version}.json").replace("\\", "/")

    report_norm = report_path.replace("\\", "/")
    report_sha = compute_sha256(report_norm)
    if not report_sha:
        raise FileNotFoundError(f"Referenced benchmark report missing: {report_norm}")

    resolved_ds_ids = dataset_ids or [
        os.path.splitext(os.path.basename(p))[0] for p in dataset_manifest_paths
    ]
    resolved_sp_ids = split_ids or [
        os.path.splitext(os.path.basename(p))[0] for p in split_manifest_paths
    ]

    manifest: Dict[str, Any] = {
        "schema_version": "protea.benchmark_manifest.v2",
        "benchmark_id": report_name,
        "manifest_version": manifest_version,
        "recorded_at_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "dataset_ids": resolved_ds_ids,
        "split_ids": resolved_sp_ids,
        "report": {"path": report_norm, "sha256": report_sha},
        "predictions": [
            {"path": p.replace("\\", "/"), "sha256": compute_sha256(p)}
            for p in prediction_paths
        ],
        "splits": [
            {"path": p.replace("\\", "/"), "sha256": compute_sha256(p)}
            for p in split_manifest_paths
        ],
        "checkpoints": [
            {"path": p.replace("\\", "/"), "sha256": compute_sha256(p)}
            for p in checkpoint_paths
        ],
        "datasets": [
            {"path": p.replace("\\", "/"), "sha256": compute_sha256(p)}
            for p in dataset_manifest_paths
        ],
        "metadata": extra_metadata or {},
    }
    if supersedes_manifest:
        manifest["supersedes"] = {
            "path": supersedes_manifest,
            "sha256": supersedes_sha256,
        }
    manifest["manifest_content_sha256"] = _canonical_hash(manifest)

    tmp_path = f"{target_path}.tmp"
    with open(tmp_path, "w", encoding="utf-8", newline="\n") as f:
        f.write(json.dumps(manifest, indent=2) + "\n")
    os.replace(tmp_path, target_path)
    return manifest


def verify_manifest(manifest_path: str) -> Dict[str, Any]:
    with open(manifest_path, "r", encoding="utf-8") as f:
        data = json.load(f)

    errors: List[str] = []
    if not data.get("schema_version") or not data.get("recorded_at_utc"):
        errors.append("Missing schema_version or recorded_at_utc")

    if "manifest_content_sha256" in data:
        recorded_self = data["manifest_content_sha256"]
        copy_body = {k: v for k, v in data.items() if k != "manifest_content_sha256"}
        if _canonical_hash(copy_body) != recorded_self:
            errors.append("Self-checksum manifest_content_sha256 mismatch (manifest tampered).")

    def _check_ref(section: str, ref: Dict[str, Any]) -> None:
        p = ref.get("path", "")
        expected = ref.get("sha256")
        if not p or not os.path.exists(p):
            errors.append(f"{section}: missing file '{p}'")
            return
        actual = compute_sha256(p)
        if expected and actual != expected:
            errors.append(f"{section}: checksum mismatch on '{p}' (expected={expected}, actual={actual})")

    rep = data.get("report", {})
    if rep:
        _check_ref("report", rep)
    for sec in ("predictions", "splits", "checkpoints", "datasets"):
        for ref in data.get(sec, []):
            _check_ref(sec, ref)

    if errors:
        raise AssertionError(f"Manifest verification failed for '{manifest_path}':\n  - " + "\n  - ".join(errors))

    return {
        "valid": True,
        "manifest_path": manifest_path.replace("\\", "/"),
        "benchmark_id": data.get("benchmark_id"),
        "manifest_version": data.get("manifest_version", 1),
        "prediction_count": len(data.get("predictions", [])),
    }


def verify_all_manifests(manifests_dir: str = "benchmarks/reports/manifests") -> List[Dict[str, Any]]:
    results = []
    for p in sorted(glob.glob(os.path.join(manifests_dir, "*.json"))):
        results.append(verify_manifest(p))
    return results
