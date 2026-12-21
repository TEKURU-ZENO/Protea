"""
PROTEA WP-14 — Immutable Frozen Benchmark Splits & Cross-Species Sample Manifests
Ensures all models, baselines, and ablations train and evaluate on the exact same
deterministic train/val/test partitions and degree-matched negative examples.
"""

from __future__ import annotations

import datetime
import hashlib
import json
import os
import random
from typing import Any, Dict, List

from benchmarks.core.dataset_loader import dataset_loader
from benchmarks.core.leakage_auditor import audit_split_integrity
from benchmarks.core.negative_sampling import sample_partition_negatives
from benchmarks.core.split_policy import split_interactome_disjoint


FROZEN_HUMAN_SPLIT_PATH = "datasets/manifests/frozen_wp14_human_family_disjoint.json"
FROZEN_CROSS_SPECIES_PATH = "datasets/manifests/frozen_wp14_cross_species_eval.json"


def _sha256_obj(obj: Any) -> str:
    payload = json.dumps(obj, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def build_or_load_frozen_human_split(seed: int = 42) -> Dict[str, Any]:
    """
    Loads or builds the immutable WP-14 Human STRING v12 family-disjoint split
    (Pfam + InterPro + MMseqs2 -s 7.5 + exhaustive all-pairs BLOSUM62 >= 0.30).
    """
    if os.path.exists(FROZEN_HUMAN_SPLIT_PATH):
        with open(FROZEN_HUMAN_SPLIT_PATH, "r", encoding="utf-8") as f:
            data = json.load(f)
        expected_sha = data.get("split_sha256")
        check_obj = {k: v for k, v in data.items() if k != "split_sha256"}
        if expected_sha and _sha256_obj(check_obj) == expected_sha:
            return data

    bundle = dataset_loader.load_species_interactome(9606)
    family_map = dataset_loader.load_uniprot_family_map(pfam_only=False)
    pos_set = set(bundle.positive_edges)

    sp = split_interactome_disjoint(
        bundle.positive_edges,
        bundle.proteins,
        bundle.sequences,
        family_map=family_map,
        mode="family_disjoint",
        val_fraction=0.15,
        test_fraction=0.20,
        seed=seed,
    )
    audit = audit_split_integrity(sp, bundle.proteins, sequences=bundle.sequences, family_map=family_map)
    if not audit["leakage_free"]:
        raise RuntimeError(f"Frozen split failed leakage integrity audit: {audit}")

    tr_nodes = sorted(sp["train_nodes"])
    va_nodes = sorted(sp["val_nodes"])
    te_nodes = sorted(sp["test_nodes"])
    neg_tr = sample_partition_negatives(sp["train_edges"], pos_set, tr_nodes, policy="degree_matched_hard", seed=seed)["negatives"]
    neg_va = sample_partition_negatives(sp["val_edges"], pos_set, va_nodes, policy="degree_matched_hard", seed=seed + 1)["negatives"]
    neg_te = sample_partition_negatives(sp["test_edges"], pos_set, te_nodes, policy="degree_matched_hard", seed=seed + 2)["negatives"]

    core = {
        "schema_version": "protea.frozen_split.v1",
        "split_id": "wp14_human_string_v12_family_disjoint_seed42",
        "seed": seed,
        "dataset_id": bundle.dataset_id,
        "dataset_manifest_sha256": bundle.manifest_sha256,
        "family_scope": "uniprot_pfam_plus_interpro_plus_mmseqs2_plus_exhaustive_blosum62",
        "audit": audit,
        "train_nodes": tr_nodes,
        "val_nodes": va_nodes,
        "test_nodes": te_nodes,
        "train_edges": [[int(u), int(v)] for u, v in sp["train_edges"]],
        "val_edges": [[int(u), int(v)] for u, v in sp["val_edges"]],
        "test_edges": [[int(u), int(v)] for u, v in sp["test_edges"]],
        "neg_train_edges": [[int(u), int(v)] for u, v in neg_tr],
        "neg_val_edges": [[int(u), int(v)] for u, v in neg_va],
        "neg_test_edges": [[int(u), int(v)] for u, v in neg_te],
        "created_at_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
    }
    core["split_sha256"] = _sha256_obj(core)
    os.makedirs(os.path.dirname(FROZEN_HUMAN_SPLIT_PATH), exist_ok=True)
    with open(FROZEN_HUMAN_SPLIT_PATH, "w", encoding="utf-8", newline="\n") as f:
        f.write(json.dumps(core, indent=2) + "\n")
    return core


def build_or_load_frozen_cross_species_eval(sample_pos: int = 3000, seed: int = 42) -> Dict[str, Any]:
    """
    Replaces naive `positive_edges[:3000]` slicing with a shuffled, frozen random sample
    of 3,000 positive + 3,000 degree-matched negative pairs for Mouse (10090) and Yeast (4932).
    """
    if os.path.exists(FROZEN_CROSS_SPECIES_PATH):
        with open(FROZEN_CROSS_SPECIES_PATH, "r", encoding="utf-8") as f:
            data = json.load(f)
        expected_sha = data.get("eval_sha256")
        check_obj = {k: v for k, v in data.items() if k != "eval_sha256"}
        if expected_sha and _sha256_obj(check_obj) == expected_sha:
            return data

    rng = random.Random(seed)
    species_out: Dict[str, Any] = {}
    for taxid, name in [(10090, "mouse_10090"), (4932, "yeast_4932")]:
        sp_b = dataset_loader.load_species_interactome(taxid)
        all_pos = list(sp_b.positive_edges)
        rng.shuffle(all_pos)
        chosen_pos = all_pos[: min(sample_pos, len(all_pos))]
        neg = sample_partition_negatives(
            chosen_pos,
            set(sp_b.positive_edges),
            list(range(len(sp_b.proteins))),
            policy="degree_matched_hard",
            seed=seed + taxid,
        )["negatives"]
        species_out[name] = {
            "taxid": taxid,
            "dataset_id": sp_b.dataset_id,
            "dataset_manifest_sha256": sp_b.manifest_sha256,
            "positive_edges": [[int(u), int(v)] for u, v in chosen_pos],
            "negative_edges": [[int(u), int(v)] for u, v in neg],
        }

    core = {
        "schema_version": "protea.frozen_cross_species_eval.v1",
        "seed": seed,
        "sampling_policy": "shuffled_uniform_without_replacement_plus_degree_matched_hard_negatives",
        "species": species_out,
        "created_at_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
    }
    core["eval_sha256"] = _sha256_obj(core)
    os.makedirs(os.path.dirname(FROZEN_CROSS_SPECIES_PATH), exist_ok=True)
    with open(FROZEN_CROSS_SPECIES_PATH, "w", encoding="utf-8", newline="\n") as f:
        f.write(json.dumps(core, indent=2) + "\n")
    return core


if __name__ == "__main__":
    h = build_or_load_frozen_human_split()
    cs = build_or_load_frozen_cross_species_eval()
    print("Frozen Human split SHA:", h["split_sha256"][:16], "nodes:", len(h["train_nodes"]), len(h["val_nodes"]), len(h["test_nodes"]))
    print("Frozen Cross-Species SHA:", cs["eval_sha256"][:16])
