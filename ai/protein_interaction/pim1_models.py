"""
PROTEA Phase 2 — Trainable Sequence-Pair Interaction Models (PIM-1)
Implements SiamesePairESM2 and CrossAttentionPairNet architectures with
validation-fitted temperature scaling and zero synthetic weight fallbacks.
"""

from __future__ import annotations

import os
from typing import Any, Dict, Optional, Tuple

import torch
import torch.nn as nn


class SiamesePairESM2(nn.Module):
    """Shared protein sequence encoder + symmetric pairwise interaction head over ESM-2 embeddings."""

    def __init__(self, in_dim: int = 640, proj_dim: int = 128, dropout: float = 0.25):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Linear(in_dim, 256),
            nn.LayerNorm(256),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(256, proj_dim),
            nn.LayerNorm(proj_dim),
        )
        self.classifier = nn.Sequential(
            nn.Linear(proj_dim * 3, 128),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(128, 1),
        )

    def encode_protein(self, x: torch.Tensor) -> torch.Tensor:
        return self.encoder(x)

    def forward(self, x_a: torch.Tensor, x_b: torch.Tensor) -> torch.Tensor:
        za = self.encoder(x_a)
        zb = self.encoder(x_b)
        pair_feat = torch.cat([za * zb, torch.abs(za - zb), 0.5 * (za + zb)], dim=-1)
        return self.classifier(pair_feat).squeeze(-1)


class CrossAttentionPairNet(nn.Module):
    """Reshapes 640-dim ESM-2 vectors into pseudo-domain tokens (16x40) for bidirectional cross-attention."""

    def __init__(self, token_count: int = 16, token_dim: int = 40, hidden_dim: int = 64, dropout: float = 0.25):
        super().__init__()
        self.token_count = token_count
        self.token_dim = token_dim
        self.proj = nn.Linear(token_dim, hidden_dim)
        self.attn = nn.MultiheadAttention(embed_dim=hidden_dim, num_heads=4, dropout=dropout, batch_first=True)
        self.norm = nn.LayerNorm(hidden_dim)
        self.head = nn.Sequential(
            nn.Linear(hidden_dim * 3, 64),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(64, 1),
        )

    def forward(self, x_a: torch.Tensor, x_b: torch.Tensor) -> torch.Tensor:
        ta = self.proj(x_a.view(-1, self.token_count, self.token_dim))
        tb = self.proj(x_b.view(-1, self.token_count, self.token_dim))
        attn_ab, _ = self.attn(ta, tb, tb)
        attn_ba, _ = self.attn(tb, ta, ta)
        pa = self.norm(ta + attn_ab).mean(dim=1)
        pb = self.norm(tb + attn_ba).mean(dim=1)
        feat = torch.cat([pa * pb, torch.abs(pa - pb), 0.5 * (pa + pb)], dim=-1)
        return self.head(feat).squeeze(-1)


class TrainedPIM1Inference:
    """Lazy checkpoint loader for trained calibrated SiamesePairESM2."""

    def __init__(self, checkpoint_path: str = "models/checkpoints/pim1_siamese_esm2_v1.pt"):
        self.checkpoint_path = checkpoint_path
        self.model: Optional[SiamesePairESM2] = None
        self.temperature: float = 1.0
        self.loaded: bool = False
        self.metrics: Dict[str, Any] = {}

    def ensure_loaded(self) -> bool:
        if self.loaded:
            return True
        if not os.path.exists(self.checkpoint_path):
            return False
        ckpt = torch.load(self.checkpoint_path, map_location="cpu", weights_only=True)
        model = SiamesePairESM2(in_dim=int(ckpt.get("in_dim", 640)), proj_dim=int(ckpt.get("proj_dim", 128)))
        model.load_state_dict(ckpt["model_state_dict"])
        model.eval()
        self.model = model
        self.temperature = float(ckpt.get("temperature", 1.0))
        self.metrics = ckpt.get("metrics", {})
        self.loaded = True
        return True

    def predict_pair_from_embeddings(self, emb_a: torch.Tensor, emb_b: torch.Tensor) -> Tuple[float, float]:
        """Returns (raw_probability, temperature_calibrated_probability)."""
        if not self.ensure_loaded() or self.model is None:
            raise RuntimeError("Trained PIM-1 Siamese checkpoint unavailable.")
        with torch.no_grad():
            xa = emb_a.float().unsqueeze(0)
            xb = emb_b.float().unsqueeze(0)
            logit = float(self.model(xa, xb).item())
            raw_prob = float(torch.sigmoid(torch.tensor(logit)).item())
            cal_prob = float(torch.sigmoid(torch.tensor(logit / max(0.05, self.temperature))).item())
        return round(raw_prob, 5), round(cal_prob, 5)


pim1_siamese_inference = TrainedPIM1Inference()
