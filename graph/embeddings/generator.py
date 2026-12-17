"""
Deterministic Graph Embedding Pipeline (SCIV-01 Task 06 & SCIV-05 Task 22)
Replaces all previous random placeholder vectors with real deterministic topological
and message-passing embedding algorithms over NetworkX graphs or the STRING interactome:
- FastRP (Chen et al., 2019): Multi-scale sparse random projection over normalized adjacency powers
- Node2Vec (Grover & Leskovec, 2016): Biased 2nd-order random walks + PPMI truncated SVD
- DeepWalk (Perozzi et al., 2014): Uniform random walks + PPMI truncated SVD
- GraphSAGE: Trained GatedDualSAGE representations (on STRING) or inductive mean-aggregation projection
"""

import os
from typing import Dict, List, Optional, Tuple
import networkx as nx
import numpy as np
from sklearn.decomposition import TruncatedSVD
from services.api.core.logging import logger


def _load_default_graph(max_nodes: int = 250) -> nx.Graph:
    """Loads a deterministic biological graph from STRING checkpoint or builds fallback test graph if absent."""
    string_path = "data/string/processed_string_graph.pt"
    if os.path.exists(string_path):
        import torch

        data = torch.load(string_path, map_location="cpu", weights_only=True)
        proteins = data["proteins"][:max_nodes]
        allowed = set(range(len(proteins)))
        g = nx.Graph()
        for p in proteins:
            g.add_node(p)
        for u, v in data["pos_edges"]:
            if u in allowed and v in allowed:
                g.add_edge(proteins[u], proteins[v], weight=1.0)
        return g

    raise FileNotFoundError(
        "No active interactome graph provided and 'data/string/processed_string_graph.pt' was not found."
    )


def _normalize_rows(mat: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(mat, axis=1, keepdims=True)
    norms = np.where(norms == 0.0, 1.0, norms)
    return (mat / norms).astype(np.float32)


class GraphEmbeddingPipeline:
    def __init__(self, embedding_dim: int = 64, seed: int = 42):
        self.dim = embedding_dim
        self.seed = seed

    def _resolve_graph(self, graph: Optional[nx.Graph]) -> nx.Graph:
        return graph if graph is not None else _load_default_graph()

    def run_fast_rp(
        self,
        graph: Optional[nx.Graph] = None,
        iteration_weights: Tuple[float, ...] = (0.0, 1.0, 0.7, 0.4),
    ) -> Dict[str, np.ndarray]:
        """Runs Fast Random Projection (FastRP) over the degree-normalized adjacency powers."""
        g = self._resolve_graph(graph)
        nodes = sorted(g.nodes())
        n = len(nodes)
        if n == 0:
            return {}

        logger.info(f"[EMBEDDINGS] Running FastRP (dim={self.dim}) over {n} nodes, {g.number_of_edges()} edges...")
        adj = nx.to_numpy_array(g, nodelist=nodes, dtype=np.float32)
        deg = adj.sum(axis=1, keepdims=True)
        deg_inv = np.where(deg > 0, 1.0 / np.sqrt(np.maximum(deg, 1.0)), 0.0)
        # Symmetric normalized adjacency D^{-1/2} A D^{-1/2}
        norm_adj = deg_inv * adj * deg_inv.T

        rng = np.random.default_rng(self.seed)
        # Sparse Achlioptas-style random projection matrix R in {-sqrt(3/d), 0, +sqrt(3/d)}
        probs = rng.random((n, self.dim))
        R = np.zeros((n, self.dim), dtype=np.float32)
        scale = np.sqrt(3.0 / float(self.dim))
        R[probs < (1.0 / 6.0)] = scale
        R[probs > (5.0 / 6.0)] = -scale

        # Propagate powers N_k = (D^{-1/2} A D^{-1/2})^k R
        acc = np.zeros((n, self.dim), dtype=np.float32)
        curr = R
        for w in iteration_weights:
            if w != 0.0:
                acc += float(w) * curr
            curr = norm_adj @ curr

        emb_mat = _normalize_rows(acc)
        return {nodes[i]: emb_mat[i] for i in range(n)}

    def _random_walk_svd(
        self,
        g: nx.Graph,
        walk_length: int,
        num_walks: int,
        p: float,
        q: float,
        window_size: int = 3,
    ) -> Dict[str, np.ndarray]:
        nodes = sorted(g.nodes())
        n = len(nodes)
        if n == 0:
            return {}
        node_idx = {u: i for i, u in enumerate(nodes)}
        rng = np.random.default_rng(self.seed)

        cooc = np.zeros((n, n), dtype=np.float32)
        neighbors_map = {u: sorted(g.neighbors(u)) for u in nodes}

        for _ in range(num_walks):
            for start in nodes:
                walk: List[str] = [start]
                while len(walk) < walk_length:
                    cur = walk[-1]
                    nbrs = neighbors_map[cur]
                    if not nbrs:
                        break
                    if len(walk) == 1 or (p == 1.0 and q == 1.0):
                        nxt = nbrs[int(rng.integers(0, len(nbrs)))]
                    else:
                        prev = walk[-2]
                        prev_nbrs = set(neighbors_map[prev])
                        weights = np.array(
                            [1.0 / p if x == prev else (1.0 if x in prev_nbrs else 1.0 / q) for x in nbrs],
                            dtype=np.float64,
                        )
                        weights /= weights.sum()
                        nxt = nbrs[int(rng.choice(len(nbrs), p=weights))]
                    walk.append(nxt)

                for i, u in enumerate(walk):
                    ui = node_idx[u]
                    for j in range(max(0, i - window_size), min(len(walk), i + window_size + 1)):
                        if i != j:
                            cooc[ui, node_idx[walk[j]]] += 1.0

        # Shifted Positive PMI (SPPMI) + TruncatedSVD
        total = max(float(cooc.sum()), 1.0)
        row_sum = cooc.sum(axis=1, keepdims=True)
        col_sum = cooc.sum(axis=0, keepdims=True)
        denom = np.maximum(row_sum * col_sum, 1e-8)
        with np.errstate(divide="ignore", invalid="ignore"):
            pmi = np.log((cooc * total) / denom)
        ppmi = np.maximum(np.nan_to_num(pmi, nan=0.0, neginf=0.0, posinf=0.0), 0.0)

        target_dim = min(self.dim, max(1, n - 1))
        if n <= 2 or np.allclose(ppmi, 0.0):
            return self.run_fast_rp(g)
        svd = TruncatedSVD(n_components=target_dim, random_state=self.seed)
        reduced = svd.fit_transform(ppmi)
        if target_dim < self.dim:
            pad = np.zeros((n, self.dim - target_dim), dtype=np.float32)
            reduced = np.hstack([reduced, pad])

        emb_mat = _normalize_rows(reduced)
        return {nodes[i]: emb_mat[i] for i in range(n)}

    def run_node2vec(
        self,
        graph: Optional[nx.Graph] = None,
        p: float = 0.5,
        q: float = 2.0,
        walk_length: int = 12,
        num_walks: int = 6,
    ) -> Dict[str, np.ndarray]:
        """Runs biased 2nd-order Node2Vec random walks + PPMI-SVD factorization."""
        g = self._resolve_graph(graph)
        logger.info(f"[EMBEDDINGS] Running Node2Vec (p={p}, q={q}, dim={self.dim}) over {g.number_of_nodes()} nodes...")
        return self._random_walk_svd(g, walk_length=walk_length, num_walks=num_walks, p=p, q=q)

    def run_deepwalk(
        self,
        graph: Optional[nx.Graph] = None,
        walk_length: int = 12,
        num_walks: int = 6,
    ) -> Dict[str, np.ndarray]:
        """Runs uniform DeepWalk random walks + PPMI-SVD factorization."""
        g = self._resolve_graph(graph)
        logger.info(f"[EMBEDDINGS] Running DeepWalk (dim={self.dim}) over {g.number_of_nodes()} nodes...")
        return self._random_walk_svd(g, walk_length=walk_length, num_walks=num_walks, p=1.0, q=1.0)

    def run_graphsage(
        self,
        graph: Optional[nx.Graph] = None,
        node_features: Optional[Dict[str, np.ndarray]] = None,
    ) -> Dict[str, np.ndarray]:
        """Runs GraphSAGE mean-aggregation representations.

        Uses the trained GatedDualSAGE foundation model when no custom graph is supplied;
        otherwise executes deterministic inductive 2-layer mean-aggregation over node features.
        """
        if graph is None and node_features is None and os.path.exists("models/checkpoints/graphsage_string_v1.pt"):
            from ai.bifm import bifm_foundation_model

            if bifm_foundation_model.is_live_loaded and bifm_foundation_model.Z_norm is not None:
                z = bifm_foundation_model.Z_norm.detach().cpu().numpy()
                return {
                    bifm_foundation_model.idx_to_node[i]: z[i].astype(np.float32)
                    for i in range(len(bifm_foundation_model.proteins))
                }

        g = self._resolve_graph(graph)
        nodes = sorted(g.nodes())
        n = len(nodes)
        if n == 0:
            return {}

        if node_features:
            X = np.vstack([node_features[u] for u in nodes]).astype(np.float32)
        else:
            # Structural degree + FastRP input features when raw sequence features aren't passed
            fastrp = self.run_fast_rp(g)
            X = np.vstack([fastrp[u] for u in nodes]).astype(np.float32)

        adj = nx.to_numpy_array(g, nodelist=nodes, dtype=np.float32)
        deg = np.maximum(adj.sum(axis=1, keepdims=True), 1.0)
        mean_adj = adj / deg

        rng = np.random.default_rng(self.seed)
        in_d = X.shape[1]
        W1 = rng.normal(0.0, 1.0 / np.sqrt(2.0 * in_d), size=(2 * in_d, self.dim)).astype(np.float32)
        W2 = rng.normal(0.0, 1.0 / np.sqrt(2.0 * self.dim), size=(2 * self.dim, self.dim)).astype(np.float32)

        h1 = np.maximum(0.0, np.hstack([X, mean_adj @ X]) @ W1)
        h2 = np.hstack([h1, mean_adj @ h1]) @ W2
        emb_mat = _normalize_rows(h2)
        return {nodes[i]: emb_mat[i] for i in range(n)}


graph_embed_pipeline = GraphEmbeddingPipeline()
