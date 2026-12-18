"""
PROTEA WP-01 — Reproducible Benchmark Runner & Full Prediction Artifact Emitter
Persists:
  - machine-readable benchmark reports under benchmarks/reports/
  - FULL gzipped per-example predictions under benchmarks/reports/predictions/
  - exact code git commit SHA, checkpoint SHA-256 hashes, dataset SHA-256 hashes, and replay CLI.
"""

from __future__ import annotations

import gzip
import hashlib
import json
import os
from typing import Any, Dict, List, Optional

from benchmarks.split_policy import BenchmarkManifest


def current_git_sha() -> str:
    head_path = ".git/HEAD"
    if not os.path.exists(head_path):
        return "workspace_uncommitted"
    with open(head_path, "r", encoding="utf-8") as f:
        ref = f.read().strip()
    if ref.startswith("ref: "):
        ref_file = os.path.join(".git", ref[5:].strip())
        if os.path.exists(ref_file):
            with open(ref_file, "r", encoding="utf-8") as rf:
                return rf.read().strip()[:7]
    return ref[:7] or "unknown"


def sha256_file(path: str) -> Optional[str]:
    if not path or not os.path.exists(path):
        return None
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def save_benchmark_report(
    report_filename: str,
    manifest: BenchmarkManifest,
    per_example_records: Optional[List[Dict[str, Any]]] = None,
    reports_dir: str = "benchmarks/reports",
    checkpoint_paths: Optional[Dict[str, str]] = None,
    replay_command: Optional[str] = None,
) -> str:
    os.makedirs(reports_dir, exist_ok=True)
    m_dict = manifest.to_dict()
    m_dict["code_commit"] = current_git_sha()

    if checkpoint_paths:
        m_dict["checkpoint_sha256s"] = {
            name: {"path": p, "sha256": sha256_file(p)} for name, p in checkpoint_paths.items()
        }
    if replay_command:
        m_dict["replay_command"] = replay_command

    payload: Dict[str, Any] = {
        "manifest": m_dict,
    }

    if per_example_records is not None:
        pred_dir = os.path.join(reports_dir, "predictions")
        os.makedirs(pred_dir, exist_ok=True)
        stem = os.path.splitext(report_filename)[0]
        pred_rel = os.path.join(pred_dir, f"{stem}_predictions.jsonl.gz").replace("\\", "/")
        with gzip.open(pred_rel, "wt", encoding="utf-8") as pf:
            for rec in per_example_records:
                pf.write(json.dumps(rec) + "\n")
        payload["sample_predictions_count"] = len(per_example_records)
        payload["full_predictions_artifact"] = {
            "path": pred_rel,
            "sha256": sha256_file(pred_rel),
            "record_count": len(per_example_records),
            "format": "jsonl.gz",
        }
        payload["per_example_predictions_preview"] = per_example_records[:50]

    out_path = os.path.join(reports_dir, report_filename)
    with open(out_path, "w", encoding="utf-8", newline="\n") as f:
        f.write(json.dumps(payload, indent=2) + "\n")
    return out_path
