"""
Deterministic Graph Snapshot & Build Manifest Utilities (SCIV-04 Task 21)
"""

import datetime
import hashlib
import json
import os
from typing import Any, Dict, List, Optional, Set, Tuple
from graph.etl.ingestion.canonical_schema import CanonicalInteraction


def build_graph_manifest(
    version: str,
    interactions: List[CanonicalInteraction],
    source_files: Optional[List[str]] = None,
    output_path: str = "graph/registry/build_manifest.json",
) -> Dict[str, Any]:
    """Computes deterministic counts, orphan/self-loop checks, and SHA-256 snapshot digest."""
    nodes: Set[str] = set()
    edge_keys: Set[Tuple[str, str]] = set()
    orphan_count = 0
    categories: Dict[str, int] = {}

    for item in interactions:
        if not item.protein_a or not item.protein_b or item.protein_a == item.protein_b:
            orphan_count += 1
            continue
        nodes.add(item.protein_a)
        nodes.add(item.protein_b)
        pair = tuple(sorted([item.protein_a, item.protein_b]))
        edge_keys.add((pair[0], pair[1]))
        categories[item.interaction_category] = categories.get(item.interaction_category, 0) + 1

    edge_digest = hashlib.sha256(
        "\n".join(f"{u}\t{v}" for u, v in sorted(edge_keys)).encode("utf-8")
    ).hexdigest()

    file_hashes: Dict[str, str] = {}
    for sf in source_files or []:
        if os.path.exists(sf):
            h = hashlib.sha256()
            with open(sf, "rb") as f:
                for chunk in iter(lambda: f.read(65536), b""):
                    h.update(chunk)
            file_hashes[sf] = h.hexdigest()[:16]

    manifest = {
        "version": version,
        "built_at": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "node_count": len(nodes),
        "unique_edge_count": len(edge_keys),
        "invalid_or_self_loop_count": orphan_count,
        "interaction_categories": categories,
        "edge_topology_sha256": edge_digest,
        "source_file_hashes": file_hashes,
        "sample_nodes": sorted(nodes)[:10],
    }

    if output_path:
        os.makedirs(os.path.dirname(output_path), exist_ok=True)
        with open(output_path, "w", encoding="utf-8") as f:
            json.dump(manifest, f, indent=2)

    return manifest


def diff_manifests(old_manifest: Dict[str, Any], new_manifest: Dict[str, Any]) -> Dict[str, Any]:
    """Compares two graph build manifests and reports structural delta."""
    return {
        "old_version": old_manifest.get("version"),
        "new_version": new_manifest.get("version"),
        "node_delta": new_manifest.get("node_count", 0) - old_manifest.get("node_count", 0),
        "edge_delta": new_manifest.get("unique_edge_count", 0) - old_manifest.get("unique_edge_count", 0),
        "topology_identical": old_manifest.get("edge_topology_sha256") == new_manifest.get("edge_topology_sha256"),
    }
