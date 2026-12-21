"""
WP-19: UnifiedBIFMv4 Evidence-Aware Gated Mixture of Experts (MoE).

Design grounded directly in WP-15 empirical ablation findings:
  - Avoids destructive high-weight InfoNCE latent collapse (-0.049 AUROC in WP-15).
  - Avoids noisy missing-modality reconstruction imputation during inference.
  - Combines calibrated specialist experts:
      1. Sequence Expert (SwiGLU + Bilinear/Hadamard over ESM-2 + 24d biochem + SLiM)
      2. Domain/PTM Expert (Pfam/InterPro/Reactome/PTM/SLiM)
      3. HPA Cellular Context Expert (Tissue + Organelle + Single-Cell nCPM)
      4. Evidence-Typed Relational Graph Expert (separating experimental vs co-expression
         channels strictly on train_nodes/train_edges, gated to 0 when unseen node deg == 0)
      5. Cross-Modal Synergy Residual Expert (masked token interaction over available heads)
  - Uses a missing-modality-aware gating network softmax(gate_logits + log(avail_mask)),
    guaranteeing exact fallback to calibrated Sequence Expert under sequence-only inference.
"""

from __future__ import annotations

from typing import Dict, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from training.ppi.train_pim1_v2 import SwiGLUBlock


class ModalityPairExpert(nn.Module):
    """Generic symmetric residual MLP expert for a single biological modality."""

    def __init__(self, in_dim: int, hidden_dim: int = 128, latent_dim: int = 64, dropout: float = 0.2):
        super().__init__()
        self.enc = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout * 0.5),
            nn.Linear(hidden_dim, latent_dim),
            nn.LayerNorm(latent_dim),
        )
        self.head = nn.Sequential(
            nn.Linear(latent_dim * 3 + 1, 96),
            nn.LayerNorm(96),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(96, 1),
        )

    def encode_node(self, x: torch.Tensor) -> torch.Tensor:
        return self.enc(x)

    def pair_logit(self, ha: torch.Tensor, hb: torch.Tensor) -> torch.Tensor:
        cos = F.cosine_similarity(ha, hb, dim=-1, eps=1e-6).unsqueeze(-1)
        feat = torch.cat([ha * hb, torch.abs(ha - hb), 0.5 * (ha + hb), cos], dim=-1)
        return self.head(feat).squeeze(-1)


class SequenceSwiGLUExpert(nn.Module):
    """Specialist SwiGLU Sequence Expert over ESM-2 + 24d biochem + SLiM counts."""

    def __init__(self, seq_dim: int = 670, proj_dim: int = 160, out_dim: int = 64, dropout: float = 0.22):
        super().__init__()
        self.in_proj = nn.Sequential(nn.Linear(seq_dim, proj_dim), nn.LayerNorm(proj_dim))
        self.res1 = SwiGLUBlock(proj_dim, proj_dim * 2, dropout=dropout)
        self.res2 = SwiGLUBlock(proj_dim, proj_dim * 2, dropout=dropout * 0.5)
        self.to_latent = nn.Sequential(nn.Linear(proj_dim, out_dim), nn.LayerNorm(out_dim))
        self.bilinear = nn.Bilinear(out_dim, out_dim, 32)
        self.head = nn.Sequential(
            nn.Linear(out_dim * 3 + 33, 128),
            nn.LayerNorm(128),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(128, 1),
        )

    def encode_node(self, x: torch.Tensor) -> torch.Tensor:
        return self.to_latent(self.res2(self.res1(self.in_proj(x))))

    def pair_logit(self, ha: torch.Tensor, hb: torch.Tensor) -> torch.Tensor:
        bil = 0.5 * (self.bilinear(ha, hb) + self.bilinear(hb, ha))
        cos = F.cosine_similarity(ha, hb, dim=-1, eps=1e-6).unsqueeze(-1)
        feat = torch.cat([ha * hb, torch.abs(ha - hb), 0.5 * (ha + hb), bil, cos], dim=-1)
        return self.head(feat).squeeze(-1)


class UnifiedBIFMv4MoENet(nn.Module):
    """
    Missing-Modality-Aware Evidence-Gated Mixture of Experts for Biological Interaction Intelligence.
    Expert ordering: [0: seq, 1: dom, 2: ctx, 3: rel_graph, 4: cross_modal_synergy]
    """

    def __init__(
        self,
        seq_dim: int = 670,
        dom_dim: int = 80,
        ctx_dim: int = 64,
        net_dim: int = 128,  # 64d physical-experimental SAGE + 64d database/coexpr SAGE
        latent_dim: int = 64,
    ):
        super().__init__()
        self.latent_dim = latent_dim
        self.seq_expert = SequenceSwiGLUExpert(seq_dim=seq_dim, proj_dim=160, out_dim=latent_dim)
        self.dom_expert = ModalityPairExpert(in_dim=dom_dim, hidden_dim=160, latent_dim=latent_dim)
        self.ctx_expert = ModalityPairExpert(in_dim=ctx_dim, hidden_dim=128, latent_dim=latent_dim)
        self.net_expert = ModalityPairExpert(in_dim=net_dim, hidden_dim=128, latent_dim=latent_dim)

        # Learnable missing tokens for cross-modal synergy head
        self.missing_dom = nn.Parameter(torch.zeros(1, latent_dim))
        self.missing_ctx = nn.Parameter(torch.zeros(1, latent_dim))

        self.synergy_node = nn.Sequential(
            nn.Linear(latent_dim * 3, 192),
            nn.LayerNorm(192),
            nn.GELU(),
            nn.Dropout(0.15),
            nn.Linear(192, latent_dim),
            nn.LayerNorm(latent_dim),
        )
        self.synergy_head = nn.Sequential(
            nn.Linear(latent_dim * 3 + 1, 128),
            nn.LayerNorm(128),
            nn.GELU(),
            nn.Dropout(0.2),
            nn.Linear(128, 1),
        )

        # Pair-aware gating network taking concatenated pairwise similarities + availability mask
        # Inputs: 5 expert logits + 4 modality dot products + 5 availability indicators = 14 dims
        self.gate_net = nn.Sequential(
            nn.Linear(14, 48),
            nn.GELU(),
            nn.Linear(48, 5),
        )

    def forward_with_details(
        self,
        sa: torch.Tensor,
        da: torch.Tensor,
        ca: torch.Tensor,
        na: torch.Tensor,
        sb: torch.Tensor,
        db: torch.Tensor,
        cb: torch.Tensor,
        nb: torch.Tensor,
        avail_dom: torch.Tensor,
        avail_ctx: torch.Tensor,
        avail_net: torch.Tensor,
    ) -> Dict[str, torch.Tensor]:
        hsa, hsb = self.seq_expert.encode_node(sa), self.seq_expert.encode_node(sb)
        hda, hdb = self.dom_expert.encode_node(da), self.dom_expert.encode_node(db)
        hca, hcb = self.ctx_expert.encode_node(ca), self.ctx_expert.encode_node(cb)
        hna, hnb = self.net_expert.encode_node(na), self.net_expert.encode_node(nb)

        z_seq = self.seq_expert.pair_logit(hsa, hsb)
        z_dom = self.dom_expert.pair_logit(hda, hdb)
        z_ctx = self.ctx_expert.pair_logit(hca, hcb)
        z_net = self.net_expert.pair_logit(hna, hnb)

        # Synergy head substitutes learnable missing token when dom/ctx absent
        m_d = avail_dom.unsqueeze(-1)
        m_c = avail_ctx.unsqueeze(-1)
        hda_eff = m_d * hda + (1.0 - m_d) * self.missing_dom
        hdb_eff = m_d * hdb + (1.0 - m_d) * self.missing_dom
        hca_eff = m_c * hca + (1.0 - m_c) * self.missing_ctx
        hcb_eff = m_c * hcb + (1.0 - m_c) * self.missing_ctx

        sya = self.synergy_node(torch.cat([hsa, hda_eff, hca_eff], dim=-1))
        syb = self.synergy_node(torch.cat([hsb, hdb_eff, hcb_eff], dim=-1))
        syn_cos = F.cosine_similarity(sya, syb, dim=-1, eps=1e-6).unsqueeze(-1)
        z_syn = self.synergy_head(torch.cat([sya * syb, torch.abs(sya - syb), 0.5 * (sya + syb), syn_cos], dim=-1)).squeeze(-1)

        avail_seq = torch.ones_like(avail_dom)
        avail_syn = torch.clamp(avail_dom + avail_ctx, max=1.0)
        mask = torch.stack([avail_seq, avail_dom, avail_ctx, avail_net, avail_syn], dim=-1)

        expert_logits = torch.stack([z_seq, z_dom, z_ctx, z_net, z_syn], dim=-1)
        dots = torch.stack(
            [
                F.cosine_similarity(hsa, hsb, dim=-1, eps=1e-6),
                F.cosine_similarity(hda, hdb, dim=-1, eps=1e-6),
                F.cosine_similarity(hca, hcb, dim=-1, eps=1e-6),
                F.cosine_similarity(hna, hnb, dim=-1, eps=1e-6),
            ],
            dim=-1,
        )
        gate_in = torch.cat([expert_logits.detach(), dots.detach(), mask], dim=-1)
        raw_gate = self.gate_net(gate_in)
        masked_gate = raw_gate.masked_fill(mask < 0.5, -1e9)
        weights = F.softmax(masked_gate, dim=-1)
        fused_logit = (weights * expert_logits).sum(dim=-1)

        return {
            "fused_logit": fused_logit,
            "expert_logits": expert_logits,
            "gate_weights": weights,
            "avail_mask": mask,
            "h_seq_a": hsa,
            "h_dom_a": hda,
            "h_ctx_a": hca,
        }
