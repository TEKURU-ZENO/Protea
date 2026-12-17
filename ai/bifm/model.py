"""
PROTEA Phase 12: Biological Intelligence Foundation Model (BIFM) - Model Layer
Honestly scoped interactome representation & link prediction model (GatedDualSAGE + ESM-2).
Enforces real model registry lookups, validation-fitted probability calibration,
and removes synthetic fixed interaction-type fractions.
"""

from __future__ import annotations
import datetime
import hashlib
import json
import os
import torch
import torch.nn.functional as F
from typing import Dict, List, Any, Optional

from ai.bifm.schema import (
    ProteinEmbedding,
    InteractionPrediction,
    InteractomeNeighbor,
    BIFMEvaluationReport,
    BIFMModelCard,
)
from ai.interaction_prediction.calibration.scaling import calibrator
from services.api.core.logging import logger

CHECKPOINT_PATH = "models/checkpoints/graphsage_string_v1.pt"
GRAPH_DATA_PATH = "data/string/processed_string_graph.pt"
REGISTRY_PATH = "models/registry.json"


class BIFMFoundationModel:
    """
    Biological Intelligence Foundation Model (BIFM).
    Scoped strictly to its verified biological capability:
    1. Produces 64-dimensional latent representations via GatedDualSAGE (ESM-2 + interactome topology).
    2. Performs pairwise link prediction with validation-fitted temperature calibration.
    3. Discovers candidate interacting partners via latent cosine similarity search.
    4. Reports empirical multi-regime, cross-species, calibration, and homology-audit metrics.
    """

    SUPPORTED_MODALITIES = {"sequence", "interactome", "multimodal_sequence_interactome"}

    def __init__(
        self,
        checkpoint_path: str = CHECKPOINT_PATH,
        graph_data_path: str = GRAPH_DATA_PATH,
        registry_path: str = REGISTRY_PATH,
    ):
        self.checkpoint_path = checkpoint_path
        self.graph_data_path = graph_data_path
        self.registry_path = registry_path
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        self.trained_model: Optional[Any] = None
        self.node_to_idx: Dict[str, int] = {}
        self.idx_to_node: Dict[int, str] = {}
        self.proteins: List[str] = []
        self.genuine_metrics: Dict[str, float] = {}
        self.baseline_comparison: Dict[str, Any] = {}

        self.X: Optional[torch.Tensor] = None
        self.msg_edge_index: Optional[torch.Tensor] = None
        self.pos_edge_set: set = set()
        self.Z: Optional[torch.Tensor] = None
        self.Z_norm: Optional[torch.Tensor] = None
        self.is_live_loaded: bool = False

        self._load_and_initialize()

    def _load_and_initialize(self) -> None:
        if not os.path.exists(self.checkpoint_path) or not os.path.exists(self.graph_data_path):
            logger.warning(f"[BIFM] Checkpoint ({self.checkpoint_path}) or graph data ({self.graph_data_path}) missing.")
            self.is_live_loaded = False
            return

        try:
            from scripts.train_graphsage_string import GraphSageLinkPredictor

            ckpt = torch.load(self.checkpoint_path, map_location=self.device, weights_only=True)
            graph_data = torch.load(self.graph_data_path, map_location=self.device, weights_only=True)

            self.node_to_idx = ckpt.get("node_to_idx", {})
            self.idx_to_node = ckpt.get("idx_to_node", {})
            self.proteins = ckpt.get("proteins", [])
            self.genuine_metrics = ckpt.get("metrics", {})
            self.baseline_comparison = ckpt.get("baseline_comparison", {})

            self.X = graph_data["x"].to(self.device)
            pos_edges = graph_data["pos_edges"]

            src, dst = [], []
            for u, v in pos_edges:
                src.extend([u, v])
                dst.extend([v, u])
                self.pos_edge_set.add((min(u, v), max(u, v)))
            self.msg_edge_index = torch.tensor([src, dst], dtype=torch.long, device=self.device)

            in_ch = self.X.shape[1]
            self.trained_model = GraphSageLinkPredictor(
                in_channels=in_ch,
                hidden_channels=128,
                out_channels=64,
            ).to(self.device)
            self.trained_model.load_state_dict(ckpt["model_state_dict"])
            self.trained_model.eval()

            with torch.no_grad():
                self.Z = self.trained_model.encode(self.X, self.msg_edge_index)
                self.Z_norm = F.normalize(self.Z, p=2, dim=-1)

            self.is_live_loaded = True
            logger.info(
                f"[BIFM] Initialized GatedDualSAGE on {len(self.proteins)} proteins "
                f"(Test ROC-AUC: {self.genuine_metrics.get('test_roc_auc', 'N/A')})."
            )
        except Exception as e:
            logger.error(f"[BIFM] Failed to load checkpoint: {e}")
            self.is_live_loaded = False

    def list_proteins(self) -> List[str]:
        return sorted(self.proteins)

    def get_protein_embedding(self, protein_symbol: str, modality: str = "interactome") -> ProteinEmbedding:
        if modality.lower() not in self.SUPPORTED_MODALITIES:
            raise NotImplementedError(
                f"Modality '{modality}' is not implemented in GatedDualSAGE checkpoint. "
                f"Supported modalities: {sorted(self.SUPPORTED_MODALITIES)}."
            )
        if not self.is_live_loaded or self.Z_norm is None:
            raise RuntimeError("BIFM checkpoint is not loaded.")

        sym = protein_symbol.strip().upper()
        if sym not in self.node_to_idx:
            raise ValueError(
                f"Protein '{protein_symbol}' not found in BIFM interactome ({len(self.proteins)} proteins indexed)."
            )

        idx = self.node_to_idx[sym]
        vec = [round(float(v), 6) for v in self.Z_norm[idx].cpu().tolist()]

        return ProteinEmbedding(
            protein_symbol=sym,
            embedding=vec,
            dim=len(vec),
            model_name="GatedDualSAGE_STRING_v1",
            provenance="STRING_v12_genuine",
        )

    def predict_link(self, protein_a: str, protein_b: str) -> InteractionPrediction:
        if not self.is_live_loaded or self.trained_model is None or self.Z is None:
            raise RuntimeError("BIFM checkpoint is not loaded.")

        sym_a = protein_a.strip().upper()
        sym_b = protein_b.strip().upper()

        missing = [p for p, s in [(protein_a, sym_a), (protein_b, sym_b)] if s not in self.node_to_idx]
        if missing:
            raise ValueError(f"Protein(s) {missing} not found in BIFM interactome.")

        u = self.node_to_idx[sym_a]
        v = self.node_to_idx[sym_b]
        query = torch.tensor([[u], [v]], dtype=torch.long, device=self.device)

        with torch.no_grad():
            logits = self.trained_model.decode(self.Z, query)
            raw_logit = float(logits.item())
            raw_prob = float(torch.sigmoid(logits).item())

        # Reload calibration params if updated on disk
        if not calibrator.is_fitted and os.path.exists(calibrator.params_path):
            calibrator._load_params()

        calibrated_prob = calibrator.calibrate(raw_prob) if calibrator.is_fitted else None
        effective_score = calibrated_prob if calibrated_prob is not None else raw_prob
        is_ground_truth_edge = (min(u, v), max(u, v)) in self.pos_edge_set

        return InteractionPrediction(
            protein_a=sym_a,
            protein_b=sym_b,
            link_probability=round(effective_score, 4),
            raw_logit=round(raw_logit, 4),
            raw_probability=round(raw_prob, 4),
            raw_score=round(raw_prob, 4),
            calibrated_score=round(calibrated_prob, 4) if calibrated_prob is not None else None,
            is_calibrated=calibrator.is_fitted,
            score_type="calibrated_interaction_probability" if calibrator.is_fitted else "uncalibrated_model_score",
            calibration_method=calibrator.method_name if calibrator.is_fitted else None,
            is_interacting=effective_score >= 0.50,
            ground_truth_in_string=is_ground_truth_edge,
            confidence_tier="HIGH" if effective_score >= 0.70 else "MODERATE" if effective_score >= 0.40 else "LOW",
            interaction_type_status="not_independently_trained",
            interaction_types={},
        )

    def predict_link_inductive(
        self,
        protein_a: str,
        protein_b: str,
        sequence_embedding_a: List[float],
    ) -> InteractionPrediction:
        """
        Genuinely integrates a live sequence embedding vector into GatedDualSAGE node features
        and runs a forward pass of the trained GNN before scoring (protein_a, protein_b).
        """
        if not self.is_live_loaded or self.trained_model is None or self.X is None or self.msg_edge_index is None:
            raise RuntimeError("BIFM checkpoint is not loaded.")

        sym_a = protein_a.strip().upper()
        sym_b = protein_b.strip().upper()
        if sym_b not in self.node_to_idx:
            raise ValueError(f"Target partner '{protein_b}' not found in BIFM interactome.")

        expected_dim = int(self.X.shape[1])
        emb_tensor = torch.tensor(sequence_embedding_a, dtype=self.X.dtype, device=self.device).flatten()
        if emb_tensor.numel() != expected_dim:
            raise ValueError(
                f"Inductive sequence embedding dimension {emb_tensor.numel()} does not match "
                f"trained GatedDualSAGE input dimension {expected_dim}."
            )

        X_live = self.X.clone()
        if sym_a in self.node_to_idx:
            u = self.node_to_idx[sym_a]
            X_live[u] = emb_tensor
        else:
            # Cold-start isolate node appended cleanly to node feature matrix
            u = X_live.shape[0]
            X_live = torch.cat([X_live, emb_tensor.unsqueeze(0)], dim=0)

        v = self.node_to_idx[sym_b]
        query = torch.tensor([[u], [v]], dtype=torch.long, device=self.device)
        with torch.no_grad():
            z_live = self.trained_model.encode(X_live, self.msg_edge_index)
            logits = self.trained_model.decode(z_live, query)
            raw_logit = float(logits.item())
            raw_prob = float(torch.sigmoid(logits).item())

        if not calibrator.is_fitted and os.path.exists(calibrator.params_path):
            calibrator._load_params()

        calibrated_prob = calibrator.calibrate(raw_prob) if calibrator.is_fitted else None
        effective_score = calibrated_prob if calibrated_prob is not None else raw_prob
        is_ground_truth_edge = (
            sym_a in self.node_to_idx and (min(u, v), max(u, v)) in self.pos_edge_set
        )

        return InteractionPrediction(
            protein_a=sym_a,
            protein_b=sym_b,
            link_probability=round(effective_score, 4),
            raw_logit=round(raw_logit, 4),
            raw_probability=round(raw_prob, 4),
            raw_score=round(raw_prob, 4),
            calibrated_score=round(calibrated_prob, 4) if calibrated_prob is not None else None,
            is_calibrated=calibrator.is_fitted,
            score_type="calibrated_interaction_probability" if calibrator.is_fitted else "uncalibrated_model_score",
            calibration_method=calibrator.method_name if calibrator.is_fitted else None,
            is_interacting=effective_score >= 0.50,
            ground_truth_in_string=is_ground_truth_edge,
            confidence_tier="HIGH" if effective_score >= 0.70 else "MODERATE" if effective_score >= 0.40 else "LOW",
            interaction_type_status="not_independently_trained",
            interaction_types={},
        )

    def find_latent_neighbors(self, protein_symbol: str, top_k: int = 5) -> List[InteractomeNeighbor]:
        if not self.is_live_loaded or self.Z_norm is None:
            raise RuntimeError("BIFM checkpoint is not loaded.")

        sym = protein_symbol.strip().upper()
        if sym not in self.node_to_idx:
            raise ValueError(f"Protein '{protein_symbol}' not found in BIFM interactome.")

        u = self.node_to_idx[sym]
        with torch.no_grad():
            target_vec = self.Z_norm[u]
            sims = torch.matmul(self.Z_norm, target_vec).cpu()

        sims[u] = -999.0
        top_indices = torch.topk(sims, k=min(top_k, len(self.proteins) - 1)).indices.tolist()
        neighbors = []
        for rank, v in enumerate(top_indices, 1):
            v_sym = self.idx_to_node[v]
            is_edge = (min(u, v), max(u, v)) in self.pos_edge_set
            neighbors.append(
                InteractomeNeighbor(
                    protein_symbol=v_sym,
                    cosine_similarity=round(float(sims[v].item()), 4),
                    is_string_edge=is_edge,
                    rank=rank,
                )
            )
        return neighbors

    def evaluate_test_split(self) -> BIFMEvaluationReport:
        if not self.genuine_metrics:
            raise RuntimeError("Genuine evaluation metrics not present in model checkpoint.")

        std_split = self.baseline_comparison.get("standard_split", {})
        return BIFMEvaluationReport(
            model_id="graphsage_string_v1",
            dataset="STRING_v12_Homo_sapiens_scaled_2000",
            node_count=len(self.proteins),
            edge_count=len(self.pos_edge_set),
            test_roc_auc=round(float(self.genuine_metrics["test_roc_auc"]), 4),
            test_pr_auc=round(float(self.genuine_metrics["test_pr_auc"]), 4),
            test_f1=round(float(self.genuine_metrics["test_f1"]), 4),
            test_accuracy=round(float(self.genuine_metrics["test_accuracy"]), 4),
            delta_roc_auc_vs_logistic=std_split.get("delta_roc_auc_vs_logistic"),
            delta_pr_auc_vs_logistic=std_split.get("delta_pr_auc_vs_logistic"),
            baseline_comparison=self.baseline_comparison,
            stratified_topology=self.baseline_comparison.get("stratified_topology", {}),
            cold_start_inductive=self.baseline_comparison.get("cold_start_inductive", {}),
        )

    def get_baseline_comparison(self) -> Dict[str, Any]:
        return self.baseline_comparison

    def get_cross_species_benchmarks(self) -> Dict[str, Any]:
        for path in [
            "data/benchmarks/cross_species_generalization_eval.json",
            "data/benchmarks/cross_species_mouse_eval.json",
        ]:
            if os.path.exists(path):
                with open(path, "r", encoding="utf-8") as f:
                    return json.load(f)
        return {}

    def get_sciv06_audit(self) -> Dict[str, Any]:
        path = "data/benchmarks/sciv06_interaction_audit.json"
        if os.path.exists(path):
            with open(path, "r", encoding="utf-8") as f:
                return json.load(f)
        return {}

    def _load_registry(self) -> Dict[str, Any]:
        if not os.path.exists(self.registry_path):
            return {"registry_version": "1.0.0", "models": {}}
        with open(self.registry_path, "r", encoding="utf-8") as f:
            return json.load(f)

    def get_model_card(self, model_id: str = "graphsage_string_v1") -> BIFMModelCard:
        reg = self._load_registry()
        models = reg.get("models", {})
        if model_id not in models:
            raise KeyError(f"Model '{model_id}' is not registered in {self.registry_path}.")
        entry = models[model_id]
        return BIFMModelCard(
            model_id=entry["model_id"],
            model_name=entry.get("model_name", "PROTEA Interactome Model"),
            version=entry.get("version", "2.1.0"),
            architecture=entry.get("architecture", "GatedDualSAGE"),
            status="PRODUCTION_RELEASED" if entry.get("release_approved") else entry.get("status", "REGISTERED"),
            measured_metrics=self.genuine_metrics,
            baseline_comparison=self.baseline_comparison,
            stratified_topology=self.baseline_comparison.get("stratified_topology", {}),
            cold_start_inductive=self.baseline_comparison.get("cold_start_inductive", {}),
            cross_species_evaluation=self.get_cross_species_benchmarks(),
        )

    def promote_model_release(
        self,
        model_id: str,
        approved_by: str,
        rationale: str,
        min_roc_auc: float = 0.90,
    ) -> Dict[str, Any]:
        reg = self._load_registry()
        models = reg.get("models", {})
        if model_id not in models:
            raise KeyError(f"Cannot release unregistered model '{model_id}'.")
        if not approved_by.strip() or not rationale.strip():
            raise ValueError("Explicit 'approved_by' and 'rationale' are required for model promotion.")

        entry = models[model_id]
        ckpt_path = entry.get("checkpoint_path", self.checkpoint_path)
        if not os.path.exists(ckpt_path):
            raise RuntimeError(f"Checkpoint file '{ckpt_path}' missing on disk; cannot promote model.")

        measured_auc = float(self.genuine_metrics.get("test_roc_auc", 0.0))
        if measured_auc < min_roc_auc:
            raise ValueError(
                f"Model '{model_id}' measured test ROC-AUC ({measured_auc:.4f}) fails release gate ({min_roc_auc:.4f})."
            )

        h = hashlib.sha256()
        with open(ckpt_path, "rb") as f:
            for chunk in iter(lambda: f.read(65536), b""):
                h.update(chunk)
        ckpt_sha = h.hexdigest()

        approval_record = {
            "approved_by": approved_by.strip(),
            "rationale": rationale.strip(),
            "min_roc_auc_gate": min_roc_auc,
            "measured_roc_auc": measured_auc,
            "checkpoint_sha256": ckpt_sha,
            "promoted_at": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        }
        entry["release_approved"] = True
        entry["status"] = "PRODUCTION_RELEASED"
        entry.setdefault("approval_history", []).append(approval_record)

        with open(self.registry_path, "w", encoding="utf-8", newline="\n") as f:
            f.write(json.dumps(reg, indent=2) + "\n")

        return {
            "model_id": model_id,
            "status": "RELEASED_TO_PRODUCTION",
            "checkpoint": ckpt_path,
            "checkpoint_sha256": ckpt_sha,
            "approval_record": approval_record,
        }
