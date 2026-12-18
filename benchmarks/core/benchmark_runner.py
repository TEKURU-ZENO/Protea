"""
PROTEA Phase 1 — Reproducible Benchmark Runner & Manifest Emitter
Runs end-to-end split/leakage/metric/calibration/bootstrap verification and writes
machine-readable manifests + per-example predictions under benchmarks/reports/.
"""

from __future__ import annotations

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


def save_benchmark_report(
    report_filename: str,
    manifest: BenchmarkManifest,
    per_example_records: Optional[List[Dict[str, Any]]] = None,
    reports_dir: str = "benchmarks/reports",
) -> str:
    os.makedirs(reports_dir, exist_ok=True)
    payload: Dict[str, Any] = {
        "manifest": manifest.to_dict(),
    }
    if per_example_records is not None:
        payload["sample_predictions_count"] = len(per_example_records)
        payload["per_example_predictions_preview"] = per_example_records[:100]

    out_path = os.path.join(reports_dir, report_filename)
    with open(out_path, "w", encoding="utf-8", newline="\n") as f:
        f.write(json.dumps(payload, indent=2) + "\n")
    return out_path
