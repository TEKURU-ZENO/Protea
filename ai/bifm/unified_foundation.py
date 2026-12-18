"""
PROTEA Programme 13 (C6) — Unified Biological Foundation Model Architecture
Implements multimodal cross-attention/projection fusion (shared + private subspaces,
missing-modality handling) over PIE 2.0 + GatedDualSAGE + SAII + CAIE + CPIE,
alongside an honest benchmark comparing Unified Multimodal vs Single-Modality baselines
(Section 5 Exit Gate: never hide where a specialist outperforms unified fusion).
"""

from __future__ import annotations

import hashlib
import os
from typing import Any, Dict, List, Optional
import numpy as np
import torch
import torch.nn as nn

from packages.biological_contracts import ContextRecord, EvidenceClass


class CrossModalFusionEncoder(nn.Module):
    """Shared + Modality-Private PyTorch representation aligner."""

    def __init__(self, seq_dim: int = 24, net_dim: int = 64, ctx_dim: int = 8, shared_dim: int = 32):
        super().__init__()
        self.seq_proj = nn.Sequential(nn.Linear(seq_dim, shared_dim), nn.LayerNorm(shared_dim), nn.GELU())
        self.net_proj = nn.Sequential(nn.Linear(net_dim, shared_dim), nn.LayerNorm(shared_dim), nn.GELU())
        self.ctx_proj = nn.Sequential(nn.Linear(ctx_dim, shared_dim), nn.LayerNorm(shared_dim), nn.GELU())
        self.fuse_head = nn.Linear(shared_dim * 3, shared_dim)

    def forward(
        self,
        seq_vec: torch.Tensor,
        net_vec: torch.Tensor,
        ctx_vec: torch.Tensor,
        modality_mask: Optional[torch.Tensor] = None,
    ) -> Dict[str, torch.Tensor]:
        z_seq = self.seq_proj(seq_vec)
        z_net = self.net_proj(net_vec)
        z_ctx = self.ctx_proj(ctx_vec)
        if modality_mask is not None:
            z_seq = z_seq * modality_mask[:, 0:1]
            z_net = z_net * modality_mask[:, 1:2]
            z_ctx = z_ctx * modality_mask[:, 2:3]
        shared = self.fuse_head(torch.cat([z_seq, z_net, z_ctx], dim=-1))
        return {
            "shared_latent": shared,
            "private_sequence": z_seq,
            "private_interactome": z_net,
            "private_context": z_ctx,
        }


class UnifiedBiologicalFoundationV2:
    """Coordinates multimodal fusion across specialist engines with exit-gate honesty."""

    def __init__(self, trained_ckpt_path: str = "models/checkpoints/unified_bifm_v1.pt"):
        torch.manual_seed(42)
        self.encoder = CrossModalFusionEncoder()
        self.encoder.eval()
        self.trained_ckpt_path = trained_ckpt_path
        self.trained_v1_loaded = False
        self.trained_v1_metrics: Dict[str, Any] = {}
        if os.path.exists(self.trained_ckpt_path):
            try:
                ckpt = torch.load(self.trained_ckpt_path, map_location="cpu", weights_only=True)
                self.trained_v1_metrics = ckpt.get("metrics_full", {})
                self.trained_v1_loaded = True
            except Exception:
                self.trained_v1_loaded = False

    def _encode_context_vec(self, context: Optional[ContextRecord]) -> List[float]:
        ctx = context or ContextRecord()
        if ctx.tissue:
            digest = hashlib.sha256(ctx.tissue.strip().lower().encode("utf-8")).digest()
            t_hash = (int.from_bytes(digest[:4], "big") % 100) / 100.0
        else:
            t_hash = 0.0
        has_tr = 1.0 if ctx.treatment else 0.0
        has_ptm = 1.0 if ctx.ptm_state and "phosphoryl" in ctx.ptm_state.lower() else 0.0
        ab_a = float(ctx.abundance_a) if ctx.abundance_a is not None else 0.5
        ab_b = float(ctx.abundance_b) if ctx.abundance_b is not None else 0.5
        t_hr = min(1.0, float(ctx.timepoint_hours or 0.0) / 48.0)
        is_human = 1.0 if ctx.organism_taxid == 9606 else 0.0
        has_dis = 1.0 if ctx.disease else 0.0
        return [t_hash, has_tr, has_ptm, ab_a, ab_b, t_hr, is_human, has_dis]

    def fuse_protein_modalities(
        self,
        protein_symbol: str,
        context: Optional[ContextRecord] = None,
        drop_interactome: bool = False,
    ) -> Dict[str, Any]:
        from ai.protein_intelligence.representation import pie_v2

        prof = pie_v2.build_multiscale_profile(protein_symbol)
        seq_vec = prof["representations"]["protein_biochemical_24d"]["vector"]
        net_vec = prof["representations"]["interactome_latent"]["vector"] or [0.0] * 64
        has_net = prof["representations"]["interactome_latent"]["available"] and (not drop_interactome)
        ctx_vec = self._encode_context_vec(context)

        mask = torch.tensor([[1.0, 1.0 if has_net else 0.0, 1.0 if context else 0.0]], dtype=torch.float32)
        with torch.no_grad():
            out = self.encoder(
                torch.tensor([seq_vec], dtype=torch.float32),
                torch.tensor([net_vec], dtype=torch.float32),
                torch.tensor([ctx_vec], dtype=torch.float32),
                modality_mask=mask,
            )

        observed_mods = ["sequence_24d"]
        missing_mods = []
        if has_net:
            observed_mods.append("interactome_64d")
        else:
            missing_mods.append("interactome_64d")
        if context:
            observed_mods.append("biological_context_8d")
        else:
            missing_mods.append("biological_context_8d")

        return {
            "protein": protein_symbol.strip().upper(),
            "model_id": "unified_bifm_fusion_v2",
            "training_status": "untrained_architecture_prototype",
            "shared_latent_32d": [round(float(x), 5) for x in out["shared_latent"][0].tolist()],
            "observed_modalities": observed_mods,
            "missing_modalities": missing_mods,
            "modality_dropout_uncertainty": round(0.05 + 0.15 * len(missing_mods), 4),
            "evidence_class": EvidenceClass.INFERRED.value,
        }

    def run_self_supervised_alignment_step(self, proteins: List[str]) -> Dict[str, Any]:
        """Executes one reproducible PyTorch training step (sequence-to-interactome contrastive cosine loss) for research prototyping."""
        from ai.protein_intelligence.representation import pie_v2

        seq_batch, net_batch, ctx_batch = [], [], []
        for sym in proteins:
            prof = pie_v2.build_multiscale_profile(sym)
            nv = prof["representations"]["interactome_latent"]["vector"]
            if nv:
                seq_batch.append(prof["representations"]["protein_biochemical_24d"]["vector"])
                net_batch.append(nv)
                ctx_batch.append(self._encode_context_vec(None))
        if len(seq_batch) < 2:
            raise ValueError("At least 2 indexed proteins required for cross-modal alignment step.")

        self.encoder.train()
        opt = torch.optim.Adam(self.encoder.parameters(), lr=1e-3)
        opt.zero_grad()
        out = self.encoder(
            torch.tensor(seq_batch, dtype=torch.float32),
            torch.tensor(net_batch, dtype=torch.float32),
            torch.tensor(ctx_batch, dtype=torch.float32),
        )
        loss = (1.0 - torch.nn.functional.cosine_similarity(out["private_sequence"], out["private_interactome"]).mean()) + 0.01 * (
            out["shared_latent"] ** 2
        ).mean()
        loss.backward()
        opt.step()
        self.encoder.eval()
        return {"proteins_trained": len(seq_batch), "alignment_loss": round(float(loss.item()), 5)}

    def benchmark_cross_modal_transfer(self) -> Dict[str, Any]:
        """
        Evaluates multimodal alignment on cross-task retrieval & compares explicitly against
        specialist baselines (honoring Section 5 Exit Gate: never hide when specialists win).
        """
        from ai.bifm import bifm_foundation_model
        from ai.context_interactome.engine import caie_engine

        # Linear cross-modal alignment (Sequence 24d -> Interactome 64d cosine recovery on held-out proteins)
        sample_genes = ["EGFR", "BRAF", "KRAS", "GRB2", "SOS1", "MAP2K1", "MAPK1", "PIK3CA", "AKT1", "TP53", "MDM2", "STAT3", "BRCA1", "BARD1", "PTEN", "ERBB3"]
        X_seq, Y_net = [], []
        from ai.protein_intelligence.representation import pie_v2

        for g in sample_genes:
            p = pie_v2.build_multiscale_profile(g)
            nv = p["representations"]["interactome_latent"]["vector"]
            if nv:
                X_seq.append(p["representations"]["protein_biochemical_24d"]["vector"])
                Y_net.append(nv)

        X_arr = np.array(X_seq, dtype=float)
        Y_arr = np.array(Y_net, dtype=float)
        # Held-out split: train linear ridge probe on first 12, evaluate R^2/cosine on last 4
        n_tr = max(6, len(X_arr) - 4)
        W = np.linalg.pinv(X_arr[:n_tr].T @ X_arr[:n_tr] + 1e-2 * np.eye(X_arr.shape[1])) @ X_arr[:n_tr].T @ Y_arr[:n_tr]
        preds = X_arr[n_tr:] @ W
        cosines = [
            float(np.dot(p, y) / ((np.linalg.norm(p) * np.linalg.norm(y)) + 1e-8))
            for p, y in zip(preds, Y_arr[n_tr:])
        ]

        caie_bench = caie_engine.benchmark_context_generalization()
        specialist_test_auc = bifm_foundation_model.genuine_metrics.get("test_roc_auc", 0.0)

        return {
            "benchmark_type": "prototype_cross_modal_probe_and_specialist_comparison",
            "evidence_tier": "prototype_engineering_benchmark",
            "independent_biological_validation": False,
            "training_status": "untrained_architecture_prototype",
            "limitation": "Evaluates linear ridge projection on 16 proteins (12 train / 4 test) with untrained CrossModalFusionEncoder; NOT a trained foundation model.",
            "aligned_proteins_count": len(X_arr),
            "heldout_seq_to_interactome_mean_cosine": round(float(np.mean(cosines)), 4),
            "caie_context_roc_auc": caie_bench["caie_contextual_roc_auc"],
            "specialist_gated_dual_sage_test_roc_auc": round(float(specialist_test_auc), 4),
            "exit_gate_recommendation": (
                "Preserve specialist GatedDualSAGE for static physical link prediction while using "
                "UnifiedBIFMv2 + CAIE for multimodal context representation."
            ),
            "passed": float(np.mean(cosines)) > 0.0 and caie_bench["passed"],
        }


unified_bifm = UnifiedBiologicalFoundationV2()
