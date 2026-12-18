"""
PROTEA Phase 5 — Trainable Context-Conditioned Interaction Model (CAIE v2)
Conditions ESM-2 protein pair representations with context descriptors
(tissue co-expression ascore, database context dscore, compartment overlap, tissue indicator).
"""

from __future__ import annotations

import torch
import torch.nn as nn


class ContextConditionedInteractionMLP(nn.Module):
    """Learns P(experimental_physical_interaction | ESM2_A, ESM2_B, ContextVector)."""

    def __init__(self, emb_dim: int = 640, ctx_dim: int = 6, dropout: float = 0.25):
        super().__init__()
        self.seq_proj = nn.Sequential(
            nn.Linear(emb_dim, 128),
            nn.LayerNorm(128),
            nn.GELU(),
        )
        self.ctx_proj = nn.Sequential(
            nn.Linear(ctx_dim, 32),
            nn.GELU(),
        )
        self.head = nn.Sequential(
            nn.Linear(128 * 3 + 32, 96),
            nn.LayerNorm(96),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(96, 1),
        )

    def forward(self, x_a: torch.Tensor, x_b: torch.Tensor, ctx: torch.Tensor) -> torch.Tensor:
        za = self.seq_proj(x_a)
        zb = self.seq_proj(x_b)
        zc = self.ctx_proj(ctx)
        feat = torch.cat([za * zb, torch.abs(za - zb), 0.5 * (za + zb), zc], dim=-1)
        return self.head(feat).squeeze(-1)
