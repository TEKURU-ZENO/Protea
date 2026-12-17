"""
Graph Topological Explainability for Interactome Link Prediction (SCIV-06)
Replaces hardcoded intermediate proteins with genuine common-neighbor & shortest-path
evidence extracted from the real STRING v12 interactome graph.
"""

import os
from collections import defaultdict, deque
from typing import Any, Dict, List

import torch


class GnnExplainer:
    def __init__(self, graph_path: str = "data/string/processed_string_graph.pt"):
        self.graph_path = graph_path
        self._proteins: List[str] = []
        self._node_to_idx: Dict[str, int] = {}
        self._adj: Dict[int, set] = defaultdict(set)
        self._loaded = False

    def _ensure_loaded(self) -> None:
        if self._loaded or not os.path.exists(self.graph_path):
            return
        data = torch.load(self.graph_path, map_location="cpu", weights_only=True)
        self._proteins = data.get("proteins", [])
        self._node_to_idx = data.get("node_to_idx", {p: i for i, p in enumerate(self._proteins)})
        for u, v in data.get("pos_edges", []):
            self._adj[u].add(v)
            self._adj[v].add(u)
        self._loaded = True

    def explain_link(self, src_id: str, dst_id: str) -> Dict[str, Any]:
        """Explains GNN link prediction using actual common neighbors and 2-hop/shortest paths in STRING v12."""
        self._ensure_loaded()
        u_sym = src_id.strip().upper()
        v_sym = dst_id.strip().upper()

        if self._loaded and u_sym in self._node_to_idx and v_sym in self._node_to_idx:
            u = self._node_to_idx[u_sym]
            v = self._node_to_idx[v_sym]
            direct_edge = v in self._adj[u]
            shared = sorted(self._adj[u] & self._adj[v], key=lambda idx: len(self._adj[idx]), reverse=True)[:5]

            intermediates = []
            attn_weights = []
            for idx in shared:
                nbr_sym = self._proteins[idx]
                # Normalized inverse-degree Adamic/Adar weight
                deg = max(len(self._adj[idx]), 2)
                w = round(1.0 / float(torch.log(torch.tensor(float(deg))).item()), 4)
                intermediates.append({"node": nbr_sym, "degree": deg, "adamic_adar_weight": w})
                attn_weights.append({"edge": f"{u_sym}-{nbr_sym}-{v_sym}", "weight": w})

            if direct_edge:
                reasoning = (
                    f"{u_sym} and {v_sym} share an observed STRING v12 physical link and "
                    f"{len(self._adj[u] & self._adj[v])} common interactome neighbors."
                )
            elif intermediates:
                top_names = ", ".join(item["node"] for item in intermediates[:3])
                reasoning = (
                    f"2-hop topological evidence connects {u_sym} and {v_sym} via shared physical bridges: {top_names}."
                )
            else:
                # BFS shortest path excluding direct edge
                queue = deque([[u]])
                visited = {u}
                shortest = []
                while queue:
                    path = queue.popleft()
                    if len(path) > 5:
                        break
                    cur = path[-1]
                    if cur == v:
                        shortest = [self._proteins[i] for i in path]
                        break
                    for nxt in self._adj[cur]:
                        if nxt not in visited:
                            visited.add(nxt)
                            queue.append(path + [nxt])
                reasoning = (
                    f"Zero direct common neighbors (CN=0); shortest observed STRING path: {' -> '.join(shortest)}."
                    if shortest
                    else f"No observed multi-hop STRING path within 4 hops between {u_sym} and {v_sym}; score driven by ESM-2 sequence branch."
                )

            return {
                "source_node": u_sym,
                "target_node": v_sym,
                "direct_string_edge": direct_edge,
                "common_neighbor_count": len(self._adj[u] & self._adj[v]),
                "node_importance": {
                    u_sym: {"degree": len(self._adj[u])},
                    v_sym: {"degree": len(self._adj[v])},
                    "intermediates": intermediates,
                },
                "attention_weights": attn_weights,
                "reasoning_path": reasoning,
            }

        return {
            "source_node": u_sym,
            "target_node": v_sym,
            "direct_string_edge": False,
            "common_neighbor_count": 0,
            "node_importance": {u_sym: {}, v_sym: {}, "intermediates": []},
            "attention_weights": [],
            "reasoning_path": f"Proteins {u_sym}/{v_sym} not indexed in local STRING v12 interactome graph; no topological explanation available.",
        }


gnn_explainer = GnnExplainer()
