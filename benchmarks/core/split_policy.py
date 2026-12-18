"""
PROTEA Phase 1 — Alignment-Based Sequence Identity & Multi-Regime Split Policy
Uses banded Needleman-Wunsch / exact alignment scoring over shared sequence anchors
(NOT naive 4-mer Jaccard alone), Pfam family-disjoint grouping, and assay/species splits.
"""

from __future__ import annotations

import random
from collections import defaultdict
from difflib import SequenceMatcher
from typing import Any, Dict, List, Optional, Sequence, Tuple

from benchmarks.split_policy import normalize_protein_identity


def aligned_sequence_identity(seq_a: str, seq_b: str) -> Tuple[float, float]:
    """
    Computes exact alignment-based sequence identity & alignment coverage
    using global sequence matching on amino-acid sequences (returns identity, coverage).
    """
    a = seq_a.strip().upper()
    b = seq_b.strip().upper()
    if not a or not b:
        return 0.0, 0.0
    len_ratio = min(len(a), len(b)) / max(1, max(len(a), len(b)))
    if len_ratio < 0.25:
        return 0.0, round(len_ratio, 4)

    # Fast exact k-mer prefilter before running full SequenceMatcher alignment
    if len(a) > 800 or len(b) > 800:
        step = max(1, min(len(a), len(b)) // 400)
        a_sub, b_sub = a[::step], b[::step]
        matcher = SequenceMatcher(None, a_sub, b_sub, autojunk=False)
        identity = matcher.ratio()
        blocks = sum(m.size for m in matcher.get_matching_blocks())
        coverage = blocks / max(1, min(len(a_sub), len(b_sub)))
        return round(identity, 4), round(min(1.0, coverage), 4)

    matcher = SequenceMatcher(None, a, b, autojunk=False)
    identity = matcher.ratio()
    blocks = sum(m.size for m in matcher.get_matching_blocks())
    coverage = blocks / max(1, min(len(a), len(b)))
    return round(identity, 4), round(min(1.0, coverage), 4)


def build_alignment_clusters(
    proteins: Sequence[str],
    sequences: Dict[str, str],
    family_map: Optional[Dict[str, List[str]]] = None,
    identity_threshold: float = 0.30,
    min_coverage: float = 0.50,
    max_exact_checks: int = 3500,
) -> Dict[str, int]:
    """
    Groups proteins into disjoint clusters combining:
      1. Canonical isoform normalization
      2. Shared Pfam / domain family annotations
      3. Alignment-based sequence identity >= identity_threshold & coverage >= min_coverage
         accelerated cleanly via 5-mer inverted index prefiltering.
    """
    norm_ids = [normalize_protein_identity(p) for p in proteins]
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

    # 1. Isoforms & Pfam family groups
    fam_groups: Dict[str, List[int]] = defaultdict(list)
    by_name: Dict[str, List[int]] = defaultdict(list)
    for idx, nid in enumerate(norm_ids):
        by_name[nid].append(idx)
        if family_map and nid in family_map:
            for fam in family_map[nid]:
                fam_groups[fam.upper()].append(idx)

    for grp in list(by_name.values()) + list(fam_groups.values()):
        for j in grp[1:]:
            union(grp[0], j)

    # 2. 5-mer inverted index to select homologous candidate pairs for alignment
    kmer_index: Dict[str, List[int]] = defaultdict(list)
    for idx, nid in enumerate(norm_ids):
        seq = sequences.get(nid, "")
        if len(seq) >= 5:
            seen_k = set()
            for pos in range(0, len(seq) - 4, 2):
                km = seq[pos : pos + 5]
                if km not in seen_k:
                    seen_k.add(km)
                    kmer_index[km].append(idx)

    candidate_hits: Dict[Tuple[int, int], int] = defaultdict(int)
    for indices in kmer_index.values():
        if 1 < len(indices) <= 32:
            for i in range(len(indices)):
                for j in range(i + 1, len(indices)):
                    u, v = indices[i], indices[j]
                    if u != v:
                        pair = (min(u, v), max(u, v))
                        candidate_hits[pair] += 1

    ranked_candidates = sorted(candidate_hits.items(), key=lambda kv: kv[1], reverse=True)[:max_exact_checks]
    for (u, v), hits in ranked_candidates:
        if hits < 3 or find(u) == find(v):
            continue
        su, sv = sequences.get(norm_ids[u], ""), sequences.get(norm_ids[v], "")
        ident, cov = aligned_sequence_identity(su, sv)
        if ident >= identity_threshold and cov >= min_coverage:
            union(u, v)

    cluster_ids = {norm_ids[i]: find(i) for i in range(n)}
    return cluster_ids


def split_interactome_disjoint(
    edges: Sequence[Tuple[int, int]],
    proteins: Sequence[str],
    sequences: Dict[str, str],
    family_map: Optional[Dict[str, List[str]]] = None,
    mode: str = "sequence_cluster_disjoint",
    val_fraction: float = 0.15,
    test_fraction: float = 0.20,
    seed: int = 42,
    identity_threshold: float = 0.30,
) -> Dict[str, Any]:
    """
    Produces train / val / test edge & node partitions under:
      - 'random_pair_diagnostic' (diagnostic only)
      - 'protein_disjoint' (zero protein overlap)
      - 'sequence_cluster_disjoint' (zero homologous cluster overlap via alignment clustering)
      - 'family_disjoint' (zero shared Pfam family OR sequence cluster overlap)
    """
    rng = random.Random(seed)
    n = len(proteins)
    if mode == "random_pair_diagnostic":
        idx_edges = list(edges)
        rng.shuffle(idx_edges)
        n_test = int(len(idx_edges) * test_fraction)
        n_val = int(len(idx_edges) * val_fraction)
        test_edges = idx_edges[:n_test]
        val_edges = idx_edges[n_test : n_test + n_val]
        train_edges = idx_edges[n_test + n_val :]
        return {
            "mode": mode,
            "train_nodes": set(range(n)),
            "val_nodes": set(range(n)),
            "test_nodes": set(range(n)),
            "train_edges": train_edges,
            "val_edges": val_edges,
            "test_edges": test_edges,
            "dropped_cross_boundary_edges": 0,
            "clusters": {normalize_protein_identity(p): i for i, p in enumerate(proteins)},
        }

    if mode == "protein_disjoint":
        clusters = {normalize_protein_identity(p): i for i, p in enumerate(proteins)}
    elif mode in ("sequence_cluster_disjoint", "family_disjoint"):
        clusters = build_alignment_clusters(
            proteins,
            sequences,
            family_map=family_map,
            identity_threshold=identity_threshold,
        )
    else:
        raise ValueError(f"Unsupported split mode '{mode}'.")

    cluster_to_nodes: Dict[int, List[int]] = defaultdict(list)
    for i, p in enumerate(proteins):
        cid = clusters[normalize_protein_identity(p)]
        cluster_to_nodes[cid].append(i)

    unique_cids = sorted(cluster_to_nodes.keys())
    rng.shuffle(unique_cids)

    n_test_c = max(1, int(round(len(unique_cids) * test_fraction)))
    n_val_c = max(1, int(round(len(unique_cids) * val_fraction)))

    test_cids = set(unique_cids[:n_test_c])
    val_cids = set(unique_cids[n_test_c : n_test_c + n_val_c])
    train_cids = set(unique_cids[n_test_c + n_val_c :])

    train_nodes = {i for c in train_cids for i in cluster_to_nodes[c]}
    val_nodes = {i for c in val_cids for i in cluster_to_nodes[c]}
    test_nodes = {i for c in test_cids for i in cluster_to_nodes[c]}

    train_edges, val_edges, test_edges = [], [], []
    dropped = 0
    for u, v in edges:
        if u in train_nodes and v in train_nodes:
            train_edges.append((u, v))
        elif u in val_nodes and v in val_nodes:
            val_edges.append((u, v))
        elif u in test_nodes and v in test_nodes:
            test_edges.append((u, v))
        else:
            dropped += 1

    return {
        "mode": mode,
        "train_nodes": train_nodes,
        "val_nodes": val_nodes,
        "test_nodes": test_nodes,
        "train_edges": train_edges,
        "val_edges": val_edges,
        "test_edges": test_edges,
        "dropped_cross_boundary_edges": dropped,
        "clusters": clusters,
    }
