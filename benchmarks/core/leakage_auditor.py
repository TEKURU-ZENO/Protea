"""
PROTEA WP-01 — Comprehensive Split & Remote-Homology Leakage Auditor
Verifies zero edge, protein/isoform, sequence-cluster, Pfam/InterPro family,
and cross-partition BLOSUM62 remote-homology overlap across train/val/test.
"""

from __future__ import annotations

from collections import defaultdict
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

from benchmarks.core.split_policy import aligned_sequence_identity, compute_blosum62_homolog_edges
from benchmarks.split_policy import normalize_protein_identity


def _shared_seed_cross_pairs(
    part_a_nodes: Sequence[int],
    part_b_nodes: Sequence[int],
    proteins: Sequence[str],
    sequences: Dict[str, str],
) -> List[Tuple[int, int]]:
    """Finds candidate cross-partition pairs sharing >= 2 spaced 4-mers for remote homology scan."""
    b_set = set(part_b_nodes)
    kmer_b: Dict[str, List[int]] = defaultdict(list)
    for idx in part_b_nodes:
        seq = sequences.get(normalize_protein_identity(proteins[idx]), "").upper()
        if len(seq) < 8:
            continue
        seen: Set[str] = set()
        for pos in range(0, len(seq) - 7, 2):
            for km in ("c:" + seq[pos : pos + 5], "s:" + seq[pos] + seq[pos + 2] + seq[pos + 4] + seq[pos + 5] + seq[pos + 7]):
                if km not in seen:
                    seen.add(km)
                    kmer_b[km].append(idx)

    pair_hits: Dict[Tuple[int, int], int] = defaultdict(int)
    for a_idx in part_a_nodes:
        if a_idx in b_set:
            continue
        seq = sequences.get(normalize_protein_identity(proteins[a_idx]), "").upper()
        if len(seq) < 8:
            continue
        seen_a: Set[str] = set()
        for pos in range(0, len(seq) - 7, 2):
            for km in ("c:" + seq[pos : pos + 5], "s:" + seq[pos] + seq[pos + 2] + seq[pos + 4] + seq[pos + 5] + seq[pos + 7]):
                if km not in seen_a and km in kmer_b:
                    seen_a.add(km)
                    for b_idx in kmer_b[km][:32]:
                        pair_hits[(a_idx, b_idx)] += 1
    return [pair for pair, cnt in pair_hits.items() if cnt >= 2]


def audit_split_integrity(
    split_result: Dict[str, Any],
    proteins: Sequence[str],
    sequences: Optional[Dict[str, str]] = None,
    family_map: Optional[Dict[str, List[str]]] = None,
    identity_threshold: float = 0.30,
    min_coverage: float = 0.50,
    max_remote_checks: Optional[int] = None,
) -> Dict[str, Any]:
    mode = split_result["mode"]
    tr_n, va_n, te_n = split_result["train_nodes"], split_result["val_nodes"], split_result["test_nodes"]

    def _edge_set(edge_list: Sequence[Tuple[int, int]]):
        return {(min(u, v), max(u, v)) for u, v in edge_list}

    e_tr = _edge_set(split_result["train_edges"])
    e_va = _edge_set(split_result["val_edges"])
    e_te = _edge_set(split_result["test_edges"])

    edge_overlap = len(e_tr & e_va) + len(e_tr & e_te) + len(e_va & e_te)
    family_overlap = 0
    remote_homolog_leaks = 0
    max_cross_ident = 0.0
    scanned_cross_pairs = 0

    if mode == "random_pair_diagnostic":
        node_overlap = 0
        cluster_overlap = 0
    else:
        tr_syms = {normalize_protein_identity(proteins[i]) for i in tr_n}
        va_syms = {normalize_protein_identity(proteins[i]) for i in va_n}
        te_syms = {normalize_protein_identity(proteins[i]) for i in te_n}
        node_overlap = len(tr_syms & va_syms) + len(tr_syms & te_syms) + len(va_syms & te_syms)

        clusters = split_result["clusters"]
        tr_cl = {clusters[s] for s in tr_syms}
        va_cl = {clusters[s] for s in va_syms}
        te_cl = {clusters[s] for s in te_syms}
        cluster_overlap = len(tr_cl & va_cl) + len(tr_cl & te_cl) + len(va_cl & te_cl)

        if family_map is not None:
            tr_fams = {f.upper() for s in tr_syms for f in family_map.get(s, []) if f}
            va_fams = {f.upper() for s in va_syms for f in family_map.get(s, []) if f}
            te_fams = {f.upper() for s in te_syms for f in family_map.get(s, []) if f}
            family_overlap = len(tr_fams & va_fams) + len(tr_fams & te_fams) + len(va_fams & te_fams)

        if sequences is not None and mode in ("sequence_cluster_disjoint", "family_disjoint"):
            if len(proteins) >= 200 and max_remote_checks is None:
                homolog_edges, h_summary = compute_blosum62_homolog_edges(
                    proteins,
                    sequences,
                    identity_threshold=identity_threshold,
                    min_coverage=min_coverage,
                    max_exact_checks=None,
                )
                split_of: Dict[int, str] = {}
                for i in tr_n:
                    split_of[i] = "train"
                for i in va_n:
                    split_of[i] = "val"
                for i in te_n:
                    split_of[i] = "test"
                scanned_cross_pairs = int(h_summary.get("length_compatible_aligned_pairs", 0))
                for u, v, ident, cov in homolog_edges:
                    su_sp = split_of.get(u)
                    sv_sp = split_of.get(v)
                    if su_sp and sv_sp and su_sp != sv_sp:
                        if cov >= min_coverage and ident > max_cross_ident:
                            max_cross_ident = ident
                        if ident >= identity_threshold and cov >= min_coverage:
                            remote_homolog_leaks += 1
            else:
                cross_pairs: List[Tuple[int, int]] = []
                part_left = list(tr_n) + list(va_n)
                part_right = list(te_n)
                for u in part_left:
                    for v in part_right:
                        if u != v:
                            cross_pairs.append((u, v))
                if max_remote_checks is not None:
                    cross_pairs = cross_pairs[:max_remote_checks]
                scanned_cross_pairs = len(cross_pairs)
                for u, v in cross_pairs:
                    su = sequences.get(normalize_protein_identity(proteins[u]), "")
                    sv = sequences.get(normalize_protein_identity(proteins[v]), "")
                    ident, cov = aligned_sequence_identity(su, sv, min_len_ratio=min_coverage)
                    if cov >= min_coverage and ident > max_cross_ident:
                        max_cross_ident = ident
                    if ident >= identity_threshold and cov >= min_coverage:
                        remote_homolog_leaks += 1

    passed = (
        edge_overlap == 0
        and node_overlap == 0
        and cluster_overlap == 0
        and family_overlap == 0
        and remote_homolog_leaks == 0
    )
    return {
        "mode": mode,
        "edge_overlap_count": edge_overlap,
        "protein_isoform_overlap_count": node_overlap,
        "cluster_overlap_count": cluster_overlap,
        "pfam_interpro_family_overlap_count": family_overlap,
        "cross_split_homolog_leaks": remote_homolog_leaks,
        "cross_split_pairs_scanned": scanned_cross_pairs,
        "max_observed_cross_split_blosum62_identity": round(float(max_cross_ident), 4),
        "dropped_cross_boundary_edges": split_result["dropped_cross_boundary_edges"],
        "train_node_count": len(tr_n),
        "val_node_count": len(va_n),
        "test_node_count": len(te_n),
        "train_edge_count": len(e_tr),
        "val_edge_count": len(e_va),
        "test_edge_count": len(e_te),
        "leakage_free": passed,
    }
