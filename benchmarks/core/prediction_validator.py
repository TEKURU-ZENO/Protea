"""
WP-32: Deterministic Per-Example Prediction Archive Schema & Integrity Validator.
"""

from __future__ import annotations

import gzip
import json
import math
import os
from typing import Any, Dict, Iterable, List, Optional, Set, Tuple

from benchmarks.core.manifest_registry import compute_sha256


def _extract_example_id(row: Dict[str, Any]) -> Optional[str]:
    for key in ("example_id", "pair_id", "complex_id", "bound_id"):
        if key in row and str(row[key]).strip():
            return str(row[key]).strip()
    if "time_s" in row:
        return f"t={row['time_s']}"
    if "drug" in row and "protein_a" in row and "protein_b" in row:
        cl = str(row.get("cell_line", "")).strip()
        return f"{cl}:{row['drug']}:{row['protein_a']}__{row['protein_b']}"
    if "protein_a" in row and "protein_b" in row:
        return f"{row['protein_a']}__{row['protein_b']}"
    return None


def _extract_entity_ok(row: Dict[str, Any]) -> bool:
    for key in ("protein_a", "gene", "complex_id", "bound_id", "target", "pair_id", "observed_readouts"):
        if key in row and row[key] is not None and str(row[key]).strip():
            return True
    return "time_s" in row


def _extract_label_ok(row: Dict[str, Any]) -> bool:
    for key in ("y_true", "dockq_true", "ddg_true", "true_ddg", "true_up_sign", "dockq", "ppERK_true_clean", "disruptive", "label"):
        if key in row and row[key] is not None:
            val = row[key]
            if isinstance(val, bool):
                return True
            if isinstance(val, (int, float)) and math.isfinite(float(val)):
                return True
    return False


def _extract_score_values(row: Dict[str, Any]) -> List[float]:
    scores = []
    for key in (
        "y_prob",
        "y_prob_gbt",
        "y_prob_lr",
        "y_prob_v4_cal",
        "y_prob_v3_cal",
        "y_prob_pim1_v2_cal",
        "y_prob_pim1_v1_cal",
        "y_prob_triple_mlp",
        "y_prob_triple_v4_blend",
        "prob_multimodal_no_leak",
        "siamese_prob",
        "pred_ddg_pim7",
        "pred_up_prob_gbt",
        "ddg_pred",
        "egnn_score",
        "physics_score",
        "hybrid_score",
        "ppERK_fitted_pred",
        "pred",
        "score",
    ):
        if key in row and row[key] is not None:
            val = row[key]
            if not isinstance(val, (int, float)) or not math.isfinite(float(val)):
                raise ValueError(f"Non-finite prediction score for '{key}': {val!r}")
            scores.append(float(val))
    return scores


def validate_prediction_archive(
    pred_path: str,
    expected_sha256: Optional[str] = None,
    allowed_splits: Optional[Set[str]] = None,
    expected_checkpoint_shas: Optional[Set[str]] = None,
    require_strict_schema: bool = False,
) -> Dict[str, Any]:
    """
    Validates every line of a `.jsonl.gz` prediction archive:
      - Verifies SHA-256 checksum if provided.
      - Checks zero duplicate `(split, model_id, seed, example_id)`.
      - Verifies non-missing ground-truth labels and finite numerical prediction scores.
      - Optionally validates split membership & checkpoint SHA association.
    """
    if not os.path.exists(pred_path):
        raise FileNotFoundError(f"Missing prediction archive: {pred_path}")

    actual_sha = compute_sha256(pred_path)
    if expected_sha256 and actual_sha != expected_sha256:
        raise ValueError(
            f"Archive SHA-256 mismatch on '{pred_path}': expected={expected_sha256}, actual={actual_sha}"
        )

    seen_keys: Set[Tuple[str, str, str, str]] = set()
    row_count = 0
    splits_seen: Set[str] = set()
    models_seen: Set[str] = set()

    with gzip.open(pred_path, "rt", encoding="utf-8") as gz:
        for line_no, raw_line in enumerate(gz, start=1):
            line = raw_line.strip()
            if not line:
                continue
            row = json.loads(line)
            row_count += 1

            ex_id = _extract_example_id(row)
            if not ex_id:
                raise ValueError(f"{pred_path}:{line_no}: missing example identifier")
            if not _extract_entity_ok(row):
                raise ValueError(f"{pred_path}:{line_no}: missing entity/protein identifier")
            if not _extract_label_ok(row):
                raise ValueError(f"{pred_path}:{line_no}: missing or invalid ground-truth label")

            scores = _extract_score_values(row)
            if not scores:
                raise ValueError(f"{pred_path}:{line_no}: missing finite prediction score")

            split_name = str(row.get("split_name") or row.get("split") or "").strip()
            model_id = str(row.get("model_id") or row.get("task") or "").strip()
            seed_val = str(row.get("seed", "")).strip()

            if require_strict_schema:
                for req in ("dataset_id", "model_id", "seed"):
                    if not row.get(req) and req != "seed":
                        raise ValueError(f"{pred_path}:{line_no}: strict schema missing '{req}'")
                if not split_name:
                    raise ValueError(f"{pred_path}:{line_no}: strict schema missing split identifier")
                if "seed" not in row:
                    raise ValueError(f"{pred_path}:{line_no}: strict schema missing 'seed'")

            if allowed_splits is not None and split_name not in allowed_splits:
                raise ValueError(f"{pred_path}:{line_no}: unexpected split '{split_name}' (allowed={sorted(allowed_splits)})")

            if expected_checkpoint_shas is not None and row.get("checkpoint_sha256"):
                if row["checkpoint_sha256"] not in expected_checkpoint_shas:
                    raise ValueError(
                        f"{pred_path}:{line_no}: unexpected checkpoint_sha256 '{row['checkpoint_sha256']}'"
                    )

            dedup_key = (split_name, model_id, seed_val, ex_id)
            if dedup_key in seen_keys:
                raise ValueError(f"{pred_path}:{line_no}: duplicate prediction record {dedup_key}")
            seen_keys.add(dedup_key)

            if split_name:
                splits_seen.add(split_name)
            if model_id:
                models_seen.add(model_id)

    if row_count == 0:
        raise ValueError(f"{pred_path}: archive contains 0 prediction rows")

    return {
        "valid": True,
        "path": pred_path.replace("\\", "/"),
        "sha256": actual_sha,
        "row_count": row_count,
        "splits": sorted(splits_seen),
        "models": sorted(models_seen),
    }


def validate_prediction_records(records: Iterable[Dict[str, Any]]) -> int:
    seen: Set[Tuple[str, str, str, str]] = set()
    n = 0
    for r in records:
        n += 1
        ex_id = _extract_example_id(r)
        if not ex_id or not _extract_entity_ok(r) or not _extract_label_ok(r):
            raise ValueError(f"Invalid prediction record #{n}: {r}")
        _extract_score_values(r)
        k = (
            str(r.get("split_name") or r.get("split") or ""),
            str(r.get("model_id") or r.get("task") or ""),
            str(r.get("seed", "")),
            ex_id,
        )
        if k in seen:
            raise ValueError(f"Duplicate prediction record {k}")
        seen.add(k)
    return n
