"""
WP-33: Immutable Training Run Provenance Tracker.

Captures complete training run records at training time:
  - unique run_id
  - git commit SHA at execution time & dirty working tree status
  - UTC timestamps & wall-clock duration
  - checkpoint path & SHA-256
  - dataset manifest paths & SHA-256s
  - split manifest paths & SHA-256s
  - hyperparameters & config_sha256
  - random seed, architecture, training script & command line
  - software versions (Python, PyTorch, PyG, scikit-learn, NumPy, SciPy)
  - hardware metadata (CPU, CUDA/GPU)

Records are written atomically to `models/provenance/runs/<run_id>.json` with
self-checksumming (`run_record_sha256`) and immutable write-once semantics.
"""

from __future__ import annotations

import datetime
import hashlib
import json
import os
import platform
import subprocess
import sys
import time
import uuid
from typing import Any, Dict, List, Optional, Sequence

from benchmarks.core.manifest_registry import compute_sha256

PROVENANCE_CLASSIFICATIONS = frozenset(
    {
        "fully_reproducible",
        "reproducible_with_limitations",
        "metrics_only_historical_result",
        "unavailable_or_unverified",
    }
)


def canonical_config_sha256(config: Dict[str, Any]) -> str:
    payload = json.dumps(config, sort_keys=True, separators=(",", ":"), default=str).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def _safe_git_info() -> Dict[str, Any]:
    try:
        commit = subprocess.check_output(
            ["git", "rev-parse", "HEAD"],
            stderr=subprocess.DEVNULL,
            text=True,
        ).strip()
        dirty = bool(
            subprocess.check_output(
                ["git", "status", "--porcelain"],
                stderr=subprocess.DEVNULL,
                text=True,
            ).strip()
        )
        return {"commit_sha": commit, "working_tree_dirty": dirty}
    except Exception:
        return {"commit_sha": "unavailable", "working_tree_dirty": None}


def collect_environment_metadata() -> Dict[str, Any]:
    versions: Dict[str, str] = {
        "python": platform.python_version(),
        "platform": platform.platform(),
    }
    hardware: Dict[str, Any] = {
        "machine": platform.machine(),
        "processor": platform.processor(),
        "cpu_count": os.cpu_count(),
        "cuda_available": False,
        "gpu_name": None,
        "device_count": 0,
    }
    for mod_name, label in (
        ("numpy", "numpy"),
        ("scipy", "scipy"),
        ("sklearn", "scikit_learn"),
        ("torch", "torch"),
        ("torch_geometric", "torch_geometric"),
        ("xgboost", "xgboost"),
    ):
        try:
            mod = __import__(mod_name)
            versions[label] = str(getattr(mod, "__version__", "unknown"))
        except Exception:
            versions[label] = "unavailable"

    try:
        import torch

        if torch.cuda.is_available():
            hardware["cuda_available"] = True
            hardware["device_count"] = int(torch.cuda.device_count())
            hardware["gpu_name"] = torch.cuda.get_device_name(0)
    except Exception:
        pass

    return {"software_versions": versions, "hardware_metadata": hardware}


def _resolve_file_refs(paths: Sequence[str]) -> List[Dict[str, Any]]:
    refs: List[Dict[str, Any]] = []
    for raw in paths:
        norm = raw.replace("\\", "/")
        sha = compute_sha256(norm) if os.path.exists(norm) else None
        refs.append({"path": norm, "sha256": sha, "exists": sha is not None})
    return refs


def record_training_run(
    *,
    model_id: str,
    model_version: str,
    architecture: str,
    checkpoint_path: str,
    training_script: str,
    dataset_manifest_paths: Sequence[str],
    split_manifest_paths: Sequence[str],
    hyperparameters: Dict[str, Any],
    seed: Optional[int],
    duration_seconds: float,
    command_line: Optional[str] = None,
    training_commit_sha: Optional[str] = None,
    working_tree_dirty: Optional[bool] = None,
    checkpoint_sha256: Optional[str] = None,
    dataset_manifest_sha256: Optional[str] = None,
    split_manifest_sha256: Optional[str] = None,
    metrics: Optional[Dict[str, Any]] = None,
    classification: str = "fully_reproducible",
    notes: Optional[str] = None,
    run_id: Optional[str] = None,
    runs_dir: str = "models/provenance/runs",
    overwrite: bool = False,
) -> Dict[str, Any]:
    """Writes an immutable self-checksummed training provenance record."""
    if classification not in PROVENANCE_CLASSIFICATIONS:
        raise ValueError(
            f"Invalid classification '{classification}'; expected one of {sorted(PROVENANCE_CLASSIFICATIONS)}"
        )

    git_info = _safe_git_info()
    resolved_commit = training_commit_sha or git_info["commit_sha"]
    resolved_dirty = git_info["working_tree_dirty"] if working_tree_dirty is None else working_tree_dirty

    norm_ckpt = checkpoint_path.replace("\\", "/")
    resolved_ckpt_sha = checkpoint_sha256 or (compute_sha256(norm_ckpt) if os.path.exists(norm_ckpt) else None)

    ds_refs = _resolve_file_refs(dataset_manifest_paths)
    sp_refs = _resolve_file_refs(split_manifest_paths)

    if not dataset_manifest_sha256 and ds_refs and ds_refs[0]["sha256"]:
        dataset_manifest_sha256 = ds_refs[0]["sha256"]
    if not split_manifest_sha256 and sp_refs and sp_refs[0]["sha256"]:
        split_manifest_sha256 = sp_refs[0]["sha256"]

    env_meta = collect_environment_metadata()
    ts_utc = datetime.datetime.now(datetime.timezone.utc).isoformat()
    safe_model = model_id.replace("/", "_").replace(" ", "_")
    resolved_run_id = run_id or f"run_{safe_model}_{datetime.datetime.now(datetime.timezone.utc).strftime('%Y%m%dT%H%M%SZ')}_{uuid.uuid4().hex[:8]}"

    os.makedirs(runs_dir, exist_ok=True)
    out_path = os.path.join(runs_dir, f"{resolved_run_id}.json").replace("\\", "/")
    if os.path.exists(out_path) and not overwrite:
        raise FileExistsError(
            f"Training run provenance '{out_path}' already exists and is immutable. "
            "Use a new run_id for new training runs."
        )

    cmd = command_line or " ".join(sys.argv)
    record: Dict[str, Any] = {
        "schema_version": "protea.training_run.v1",
        "run_id": resolved_run_id,
        "model_id": model_id,
        "model_version": model_version,
        "architecture": architecture,
        "classification": classification,
        "recorded_at_utc": ts_utc,
        "training_commit_sha": resolved_commit,
        "working_tree_dirty": resolved_dirty,
        "training_script": training_script.replace("\\", "/"),
        "command_line": cmd,
        "seed": seed,
        "duration_seconds": round(float(duration_seconds), 3),
        "hyperparameters": hyperparameters,
        "config_sha256": canonical_config_sha256(hyperparameters),
        "checkpoint": {
            "path": norm_ckpt,
            "sha256": resolved_ckpt_sha,
            "exists": os.path.exists(norm_ckpt),
        },
        "datasets": ds_refs,
        "dataset_manifest_sha256": dataset_manifest_sha256,
        "splits": sp_refs,
        "split_manifest_sha256": split_manifest_sha256,
        "software_versions": env_meta["software_versions"],
        "hardware_metadata": env_meta["hardware_metadata"],
        "metrics": metrics or {},
        "notes": notes or "",
    }
    record = json.loads(json.dumps(record, default=str))
    record["run_record_sha256"] = canonical_config_sha256(record)

    tmp = f"{out_path}.tmp"
    with open(tmp, "w", encoding="utf-8", newline="\n") as f:
        f.write(json.dumps(record, indent=2) + "\n")
    os.replace(tmp, out_path)
    return record


def verify_training_run_record(run_path: str) -> Dict[str, Any]:
    """Verifies structural completeness & self-checksum of a recorded training run."""
    with open(run_path, "r", encoding="utf-8") as f:
        data = json.load(f)

    errors: List[str] = []
    if data.get("schema_version") != "protea.training_run.v1":
        errors.append("Invalid or missing schema_version")

    recorded_self = data.get("run_record_sha256")
    if not recorded_self:
        errors.append("Missing run_record_sha256")
    else:
        body = {k: v for k, v in data.items() if k != "run_record_sha256"}
        if canonical_config_sha256(body) != recorded_self:
            errors.append("Self-checksum run_record_sha256 mismatch")

    cls = data.get("classification")
    if cls not in PROVENANCE_CLASSIFICATIONS:
        errors.append(f"Invalid classification: {cls}")

    ckpt = data.get("checkpoint", {})
    c_path = ckpt.get("path")
    c_sha = ckpt.get("sha256")
    if c_path and os.path.exists(c_path) and c_sha:
        actual = compute_sha256(c_path)
        if actual != c_sha:
            errors.append(f"Checkpoint SHA mismatch on '{c_path}': expected={c_sha}, actual={actual}")

    if cls == "fully_reproducible":
        if not data.get("training_commit_sha") or data.get("training_commit_sha") == "unavailable":
            errors.append("fully_reproducible run missing valid training_commit_sha")
        if not c_sha:
            errors.append("fully_reproducible run missing checkpoint sha256")
        if not data.get("config_sha256"):
            errors.append("fully_reproducible run missing config_sha256")
        if not data.get("dataset_manifest_sha256"):
            errors.append("fully_reproducible run missing dataset_manifest_sha256")
        if not data.get("split_manifest_sha256"):
            errors.append("fully_reproducible run missing split_manifest_sha256")

    if errors:
        raise AssertionError(f"Training run provenance verification failed for '{run_path}': " + "; ".join(errors))

    return {
        "valid": True,
        "run_id": data["run_id"],
        "model_id": data["model_id"],
        "classification": cls,
        "run_path": run_path.replace("\\", "/"),
    }


class TrainingRunTracker:
    """Context manager around training scripts to automatically emit run provenance."""

    def __init__(
        self,
        *,
        model_id: str,
        model_version: str,
        architecture: str,
        checkpoint_path: str,
        training_script: str,
        dataset_manifest_paths: Sequence[str],
        split_manifest_paths: Sequence[str],
        hyperparameters: Dict[str, Any],
        seed: Optional[int],
        classification: str = "fully_reproducible",
        notes: Optional[str] = None,
        run_id: Optional[str] = None,
        runs_dir: str = "models/provenance/runs",
    ) -> None:
        self.kwargs = {
            "model_id": model_id,
            "model_version": model_version,
            "architecture": architecture,
            "checkpoint_path": checkpoint_path,
            "training_script": training_script,
            "dataset_manifest_paths": list(dataset_manifest_paths),
            "split_manifest_paths": list(split_manifest_paths),
            "hyperparameters": dict(hyperparameters),
            "seed": seed,
            "classification": classification,
            "notes": notes,
            "run_id": run_id,
            "runs_dir": runs_dir,
        }
        self._start = 0.0
        self.metrics: Dict[str, Any] = {}
        self.record: Optional[Dict[str, Any]] = None

    def __enter__(self) -> "TrainingRunTracker":
        self._start = time.time()
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        if exc_type is not None:
            return
        dur = max(0.001, time.time() - self._start)
        self.record = record_training_run(
            **self.kwargs,
            duration_seconds=dur,
            metrics=self.metrics,
        )
