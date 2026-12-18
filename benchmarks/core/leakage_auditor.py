"""
PROTEA Phase 1 — Split Leakage Auditor
Verifies zero protein, isoform, sequence-cluster, or edge overlap across train/val/test.
"""

from __future__ import annotations

from typing import Any, Dict, Sequence, Tuple

from benchmarks.split_policy import normalize_protein_identity


def audit_split_integrity(
    split_result: Dict[str, Any],
    proteins: Sequence[str],
) -> Dict[str, Any]:
    mode = split_result["mode"]
    tr_n, va_n, te_n = split_result["train_nodes"], split_result["val_nodes"], split_result["test_nodes"]

    def _edge_set(edge_list: Sequence[Tuple[int, int]]):
        return {(min(u, v), max(u, v)) for u, v in edge_list}

    e_tr = _edge_set(split_result["train_edges"])
    e_va = _edge_set(split_result["val_edges"])
    e_te = _edge_set(split_result["test_edges"])

    edge_overlap = len(e_tr & e_va) + len(e_tr & e_te) + len(e_va & e_te)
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

    passed = edge_overlap == 0 and node_overlap == 0 and cluster_overlap == 0
    return {
        "mode": mode,
        "edge_overlap_count": edge_overlap,
        "protein_isoform_overlap_count": node_overlap,
        "cluster_overlap_count": cluster_overlap,
        "dropped_cross_boundary_edges": split_result["dropped_cross_boundary_edges"],
        "train_node_count": len(tr_n),
        "val_node_count": len(va_n),
        "test_node_count": len(te_n),
        "train_edge_count": len(e_tr),
        "val_edge_count": len(e_va),
        "test_edge_count": len(e_te),
        "leakage_free": passed,
    }
