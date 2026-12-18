"""
PROTEA Phase 1 — Explicit Negative Sampling Policies
Supports uniform random negatives and degree-matched hard negatives inside a partition,
while explicitly flagging unobserved pairs as non-verified non-interactions.
"""

from __future__ import annotations

import random
from collections import defaultdict
from typing import Dict, List, Sequence, Set, Tuple


def sample_partition_negatives(
    pos_edges_in_split: Sequence[Tuple[int, int]],
    all_positive_edge_set: Set[Tuple[int, int]],
    allowed_nodes: Sequence[int],
    policy: str = "degree_matched_hard",
    ratio: float = 1.0,
    seed: int = 42,
) -> Dict[str, object]:
    """
    Samples negative pairs strictly within `allowed_nodes` that do NOT exist in `all_positive_edge_set`.
    `policy='degree_matched_hard'` preserves target degree distribution per split.
    """
    rng = random.Random(seed)
    nodes = sorted(set(allowed_nodes))
    if len(nodes) < 2 or not pos_edges_in_split:
        return {"policy": policy, "negatives": [], "unobserved_negative_caveat": True}

    target_count = int(round(len(pos_edges_in_split) * ratio))
    chosen: Set[Tuple[int, int]] = set()
    neg_list: List[Tuple[int, int]] = []

    if policy == "degree_matched_hard":
        # Bin nodes by degree to match degree distribution cleanly
        deg: Dict[int, int] = defaultdict(int)
        for u, v in pos_edges_in_split:
            deg[u] += 1
            deg[v] += 1
        nodes_by_deg = sorted(nodes, key=lambda n: deg.get(n, 0))
        q_size = max(1, len(nodes_by_deg) // 4)
        buckets = [nodes_by_deg[i : i + q_size] for i in range(0, len(nodes_by_deg), q_size)]
        node_to_bucket = {}
        for b_idx, b_nodes in enumerate(buckets):
            for nd in b_nodes:
                node_to_bucket[nd] = b_idx

        attempts = 0
        max_attempts = target_count * 40
        idx = 0
        while len(neg_list) < target_count and attempts < max_attempts:
            attempts += 1
            u, v = pos_edges_in_split[idx % len(pos_edges_in_split)]
            idx += 1
            bu = buckets[node_to_bucket.get(u, 0)]
            bv = buckets[node_to_bucket.get(v, 0)]
            nu = rng.choice(bu)
            nv = rng.choice(bv)
            if nu == nv:
                continue
            pair = (min(nu, nv), max(nu, nv))
            if pair in all_positive_edge_set or pair in chosen:
                continue
            chosen.add(pair)
            neg_list.append(pair)
    elif policy == "uniform":
        attempts = 0
        max_attempts = target_count * 30
        while len(neg_list) < target_count and attempts < max_attempts:
            attempts += 1
            nu = rng.choice(nodes)
            nv = rng.choice(nodes)
            if nu == nv:
                continue
            pair = (min(nu, nv), max(nu, nv))
            if pair in all_positive_edge_set or pair in chosen:
                continue
            chosen.add(pair)
            neg_list.append(pair)
    else:
        raise ValueError(f"Unsupported negative sampling policy '{policy}'.")

    return {
        "policy": policy,
        "requested_count": target_count,
        "sampled_count": len(neg_list),
        "negatives": neg_list,
        "unobserved_negative_caveat": "Unobserved pairs are statistical negatives, not experimentally verified non-interactions.",
    }
