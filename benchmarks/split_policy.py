"""
PROTEA P1 Benchmark Split Policy & Reproducible Manifest Builder (Section 8.2 & 8.4)
Enforces canonical isoform resolution, sequence-cluster / Pfam-family disjoint splitting,
leakage auditing, and Section 8.4 machine-readable benchmark manifests.
"""

from __future__ import annotations

import hashlib
import json
import os
import platform
import random
from collections import defaultdict
from dataclasses import asdict, dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

import yaml


def normalize_protein_identity(identifier: str) -> str:
    """Normalizes isoform suffixes (e.g. 'P00533-2' -> 'P00533') so isoforms never leak across splits."""
    ident = identifier.strip().upper()
    if "-" in ident and ident.split("-")[-1].isdigit():
        return ident.rsplit("-", 1)[0]
    return ident


def _kmer_set(seq: str, k: int = 4) -> Set[str]:
    clean = seq.strip().upper()
    if len(clean) < k:
        return {clean} if clean else set()
    return {clean[i : i + k] for i in range(len(clean) - k + 1)}


def _seq_similarity(seq_a: str, seq_b: str) -> float:
    ka, kb = _kmer_set(seq_a), _kmer_set(seq_b)
    if not ka or not kb:
        return 0.0
    return len(ka & kb) / max(1, min(len(ka), len(kb)))


def cluster_family_and_sequence_groups(
    proteins: Sequence[Dict[str, Any]],
    identity_threshold: float = 0.40,
) -> Dict[str, str]:
    """
    Assigns every normalized protein to a connected cluster based on shared Pfam/domain families
    and sequence overlap >= identity_threshold (preventing homologous/isoform train-test leakage).
    Each item in `proteins` accepts: {'id': str, 'sequence': Optional[str], 'families': List[str]}.
    """
    norm_ids = [normalize_protein_identity(str(p["id"])) for p in proteins]
    n = len(norm_ids)
    parent = list(range(n))

    def find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(a: int, b: int) -> None:
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[rb] = ra

    # 1. Isoform / identical canonical protein grouping
    by_norm: Dict[str, List[int]] = defaultdict(list)
    by_family: Dict[str, List[int]] = defaultdict(list)
    for idx, p in enumerate(proteins):
        by_norm[norm_ids[idx]].append(idx)
        for fam in p.get("families", []) or []:
            if fam:
                by_family[str(fam).upper()].append(idx)

    for indices in by_norm.values():
        for j in indices[1:]:
            union(indices[0], j)
    for indices in by_family.values():
        for j in indices[1:]:
            union(indices[0], j)

    # 2. Sequence homology clustering
    for i in range(n):
        si = str(proteins[i].get("sequence") or "")
        if not si:
            continue
        for j in range(i + 1, n):
            if find(i) == find(j):
                continue
            sj = str(proteins[j].get("sequence") or "")
            if sj and _seq_similarity(si, sj) >= identity_threshold:
                union(i, j)

    clusters: Dict[str, str] = {}
    for idx in range(n):
        root = find(idx)
        clusters[norm_ids[idx]] = f"cluster_{root}"
    return clusters


def partition_disjoint_pairs(
    pairs: Sequence[Tuple[str, str, int]],
    proteins: Sequence[Dict[str, Any]],
    test_fraction: float = 0.25,
    seed: int = 42,
    identity_threshold: float = 0.40,
) -> Dict[str, Any]:
    """
    Splits interaction pairs (protein_a, protein_b, label) strictly by cluster/family so NO
    protein, isoform, Pfam family, or sequence cluster spans both train and test.
    """
    clusters = cluster_family_and_sequence_groups(proteins, identity_threshold=identity_threshold)
    unique_clusters = sorted(set(clusters.values()))
    rng = random.Random(seed)
    rng.shuffle(unique_clusters)

    n_test = max(1, int(round(len(unique_clusters) * test_fraction))) if len(unique_clusters) > 1 else 0
    test_clusters = set(unique_clusters[:n_test])
    train_clusters = set(unique_clusters[n_test:])

    train_pairs, test_pairs, dropped_cross_pairs = [], [], []
    for a, b, label in pairs:
        na, nb = normalize_protein_identity(a), normalize_protein_identity(b)
        ca, cb = clusters.get(na, f"iso:{na}"), clusters.get(nb, f"iso:{nb}")
        if ca in test_clusters and cb in test_clusters:
            test_pairs.append((na, nb, int(label)))
        elif ca in train_clusters and cb in train_clusters:
            train_pairs.append((na, nb, int(label)))
        else:
            # Cross-boundary edges cannot belong to either disjoint partition without leakage
            dropped_cross_pairs.append((na, nb, int(label)))

    train_entities = {p for pair in train_pairs for p in pair[:2]}
    test_entities = {p for pair in test_pairs for p in pair[:2]}
    assert len(train_entities & test_entities) == 0, "Disjoint split violation: overlapping entities!"
    assert len({clusters.get(e) for e in train_entities} & {clusters.get(e) for e in test_entities}) == 0

    return {
        "split_policy": "family_and_sequence_cluster_disjoint",
        "train_count": len(train_pairs),
        "test_count": len(test_pairs),
        "dropped_cross_boundary_count": len(dropped_cross_pairs),
        "train_pairs": train_pairs,
        "test_pairs": test_pairs,
        "cluster_count": len(unique_clusters),
        "zero_entity_and_family_leakage": True,
    }


@dataclass
class BenchmarkManifest:
    """Section 8.4 machine-readable benchmark provenance manifest."""

    benchmark_id: str
    benchmark_version: str
    git_commit_sha: str
    dataset_versions: Dict[str, str]
    dataset_manifest_hashes: Dict[str, str]
    protein_identifier_mapping_version: str
    split_definition: str
    homology_cluster_version: str
    negative_sampling_policy: str
    model_id: str
    model_checkpoint_hash: str
    hyperparameters: Dict[str, Any]
    random_seed: int
    hardware_and_software_versions: Dict[str, str]
    metrics: Dict[str, Any]
    confidence_intervals: Dict[str, Any] = field(default_factory=dict)
    calibration_results: Dict[str, Any] = field(default_factory=dict)
    failure_cases: List[str] = field(default_factory=list)
    limitations: List[str] = field(default_factory=list)
    evidence_tier: str = "prototype_engineering_benchmark"

    def to_dict(self) -> Dict[str, Any]:
        d = asdict(self)
        d["manifest_sha256"] = hashlib.sha256(json.dumps(d, sort_keys=True, default=str).encode("utf-8")).hexdigest()
        return d


def load_benchmark_registry(registry_dir: str = "benchmarks/registry") -> Dict[str, Any]:
    """Loads all YAML files from benchmarks/registry/."""
    loaded: Dict[str, Any] = {}
    for fname in ("datasets.yaml", "tasks.yaml", "splits.yaml", "metrics.yaml", "baselines.yaml"):
        fpath = os.path.join(registry_dir, fname)
        if os.path.exists(fpath):
            with open(fpath, "r", encoding="utf-8") as f:
                loaded[fname.replace(".yaml", "")] = yaml.safe_load(f)
    loaded["runtime_platform"] = platform.platform()
    return loaded
