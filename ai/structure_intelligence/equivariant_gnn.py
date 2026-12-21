"""
WP-18: SE(3)/E(3)-Invariant Residue Interface EGNN Scorer (SAII v2).

Constructs a 3D residue-level bipartite + local neighborhood graph from C_alpha
coordinates of two docked chains and predicts complex interface quality (DockQ)
via radial-basis E(3)-invariant message passing. Because all edge messages and
coordinate updates depend strictly on pairwise Euclidean distances ||x_i - x_j||,
predictions are provably invariant under arbitrary 3D rigid rotations R in SO(3)
and translations t in R^3.
"""

from __future__ import annotations

from typing import Any, Dict, List, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

_AA_LIST = [
    "ALA", "ARG", "ASN", "ASP", "CYS", "GLN", "GLU", "GLY", "HIS", "ILE",
    "LEU", "LYS", "MET", "PHE", "PRO", "SER", "THR", "TRP", "TYR", "VAL",
]
_AA_IDX = {aa: i for i, aa in enumerate(_AA_LIST)}
_HYDROPHOBIC = {"ALA", "VAL", "LEU", "ILE", "PHE", "TRP", "MET", "PRO"}
_POS_CHARGE = {"LYS", "ARG", "HIS"}
_NEG_CHARGE = {"ASP", "GLU"}
_AROMATIC = {"PHE", "TRP", "TYR", "HIS"}


def build_interface_residue_graph(
    atoms_a: List[Dict[str, Any]],
    atoms_b: List[Dict[str, Any]],
    max_interface_residues: int = 80,
    inter_cutoff: float = 16.0,
) -> Dict[str, torch.Tensor]:
    """
    Extracts interface C_alpha residues (closest to partner chain) and builds an
    E(3)-invariant residue interaction graph:
      node_feat: (N, 26) -> 20 AA one-hot + [is_hydrophobic, is_pos, is_neg, is_aromatic, chain_flag, min_partner_dist_norm]
      coords:    (N, 3)  -> C_alpha 3D coordinates in Angstroms
      edge_index:(2, E)  -> intra-chain (<=8A) + inter-chain (<=inter_cutoff A)
      edge_type: (E, 1)  -> 1.0 if inter-chain else 0.0
    """

    def _ca_residues(atoms: List[Dict[str, Any]], chain_flag: float):
        seen = set()
        out = []
        for a in atoms:
            if a["atom"] == "CA" and a["res_seq"] not in seen:
                seen.add(a["res_seq"])
                out.append((a["res_name"], a["coord"], chain_flag))
        return out

    ca_a = _ca_residues(atoms_a, 0.0)
    ca_b = _ca_residues(atoms_b, 1.0)
    if not ca_a or not ca_b:
        return {
            "node_feat": torch.zeros((2, 26), dtype=torch.float32),
            "coords": torch.tensor([[0.0, 0.0, 0.0], [20.0, 0.0, 0.0]], dtype=torch.float32),
            "edge_index": torch.tensor([[0, 1], [1, 0]], dtype=torch.long),
            "edge_type": torch.tensor([[1.0], [1.0]], dtype=torch.float32),
        }

    xa = np.vstack([c[1] for c in ca_a])
    xb = np.vstack([c[1] for c in ca_b])
    d_ab = np.linalg.norm(xa[:, None, :] - xb[None, :, :], axis=-1)
    min_d_a = d_ab.min(axis=1)
    min_d_b = d_ab.min(axis=0)

    half = max(8, max_interface_residues // 2)
    idx_a = np.argsort(min_d_a)[:half]
    idx_b = np.argsort(min_d_b)[:half]

    selected: List[Tuple[str, np.ndarray, float, float]] = []
    for i in idx_a:
        selected.append((ca_a[i][0], ca_a[i][1], 0.0, float(min_d_a[i])))
    for j in idx_b:
        selected.append((ca_b[j][0], ca_b[j][1], 1.0, float(min_d_b[j])))

    feats = []
    coords = []
    for res_name, xyz, ch, min_d in selected:
        oh = [0.0] * 20
        if res_name in _AA_IDX:
            oh[_AA_IDX[res_name]] = 1.0
        phys = [
            1.0 if res_name in _HYDROPHOBIC else 0.0,
            1.0 if res_name in _POS_CHARGE else 0.0,
            1.0 if res_name in _NEG_CHARGE else 0.0,
            1.0 if res_name in _AROMATIC else 0.0,
            ch,
            min(30.0, min_d) / 30.0,
        ]
        feats.append(oh + phys)
        coords.append(xyz)

    coords_arr = np.vstack(coords).astype(np.float32)
    feats_arr = np.array(feats, dtype=np.float32)
    chain_arr = feats_arr[:, 24]

    n = len(selected)
    dmat = np.linalg.norm(coords_arr[:, None, :] - coords_arr[None, :, :], axis=-1)
    src, dst, etype = [], [], []
    for i in range(n):
        for j in range(n):
            if i == j:
                continue
            inter = chain_arr[i] != chain_arr[j]
            cutoff = inter_cutoff if inter else 8.5
            if dmat[i, j] <= cutoff:
                src.append(i)
                dst.append(j)
                etype.append(1.0 if inter else 0.0)

    if not src:
        # Fallback connect closest inter-chain pair so graph is non-empty
        na = len(idx_a)
        sub_d = dmat[:na, na:]
        bi, bj = np.unravel_index(np.argmin(sub_d), sub_d.shape)
        src = [int(bi), int(na + bj)]
        dst = [int(na + bj), int(bi)]
        etype = [1.0, 1.0]

    return {
        "node_feat": torch.tensor(feats_arr, dtype=torch.float32),
        "coords": torch.tensor(coords_arr, dtype=torch.float32),
        "edge_index": torch.tensor([src, dst], dtype=torch.long),
        "edge_type": torch.tensor(etype, dtype=torch.float32).unsqueeze(-1),
    }


class EGNNLayer(nn.Module):
    """E(n)-equivariant radial message passing layer (Satorras et al.)."""

    def __init__(self, hidden_dim: int = 64, num_rbf: int = 16):
        super().__init__()
        self.register_buffer("rbf_centers", torch.linspace(2.0, 16.0, num_rbf))
        self.rbf_gamma = 0.5
        self.edge_mlp = nn.Sequential(
            nn.Linear(hidden_dim * 2 + num_rbf + 1, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.SiLU(),
        )
        self.coord_mlp = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.SiLU(),
            nn.Linear(hidden_dim // 2, 1),
        )
        self.node_mlp = nn.Sequential(
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
        )
        self.norm = nn.LayerNorm(hidden_dim)

    def forward(
        self,
        h: torch.Tensor,
        x: torch.Tensor,
        edge_index: torch.Tensor,
        edge_type: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        src, dst = edge_index[0], edge_index[1]
        diff = x[src] - x[dst]
        dist_sq = (diff ** 2).sum(dim=-1, keepdim=True)
        dist = torch.sqrt(dist_sq + 1e-8)
        rbf = torch.exp(-self.rbf_gamma * (dist - self.rbf_centers) ** 2)

        m_ij = self.edge_mlp(torch.cat([h[src], h[dst], rbf, edge_type], dim=-1))

        # Equivariant coordinate shift normalized by distance
        coord_weight = self.coord_mlp(m_ij) / (dist + 1.0)
        dx = torch.zeros_like(x)
        dx.index_add_(0, src, diff * coord_weight * 0.05)
        x_new = x + dx

        agg = torch.zeros_like(h)
        agg.index_add_(0, src, m_ij)
        deg = torch.zeros((h.shape[0], 1), device=h.device, dtype=h.dtype)
        deg.index_add_(0, src, torch.ones((src.shape[0], 1), device=h.device, dtype=h.dtype))
        agg = agg / torch.clamp(deg, min=1.0)

        h_new = self.norm(h + self.node_mlp(torch.cat([h, agg], dim=-1)))
        return h_new, x_new


class InterfaceEGNNDockQScorer(nn.Module):
    """
    SE(3)-Invariant Interface Quality / DockQ Predictor over 3D residue graphs.
    Pools updated inter-chain interface embeddings + physical contact statistics.
    """

    def __init__(self, node_in_dim: int = 26, hidden_dim: int = 64, num_layers: int = 3):
        super().__init__()
        self.embed = nn.Sequential(
            nn.Linear(node_in_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.SiLU(),
        )
        self.layers = nn.ModuleList([EGNNLayer(hidden_dim=hidden_dim) for _ in range(num_layers)])
        self.head = nn.Sequential(
            nn.Linear(hidden_dim * 2 + 4, 64),
            nn.LayerNorm(64),
            nn.SiLU(),
            nn.Dropout(0.15),
            nn.Linear(64, 32),
            nn.SiLU(),
            nn.Linear(32, 1),
        )

    def forward(
        self,
        node_feat: torch.Tensor,
        coords: torch.Tensor,
        edge_index: torch.Tensor,
        edge_type: torch.Tensor,
        geom_scalars: torch.Tensor,
    ) -> torch.Tensor:
        h = self.embed(node_feat)
        x = coords
        for layer in self.layers:
            h, x = layer(h, x, edge_index, edge_type)

        ch = node_feat[:, 24]
        mask_a = ch < 0.5
        mask_b = ch >= 0.5
        ha = h[mask_a].mean(dim=0) if mask_a.any() else h.mean(dim=0)
        hb = h[mask_b].mean(dim=0) if mask_b.any() else h.mean(dim=0)
        sym_pair = torch.cat([0.5 * (ha + hb), torch.abs(ha - hb), geom_scalars], dim=-1)
        return torch.sigmoid(self.head(sym_pair)).squeeze(-1)
