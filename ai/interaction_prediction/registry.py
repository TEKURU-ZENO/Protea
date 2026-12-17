import json
import os
from typing import Any, Dict, Type
from ai.interaction_prediction.models.base import BasePredictionModel
from services.api.core.logging import logger


class ModelRegistry:
    def __init__(self):
        self._models: Dict[str, Type[BasePredictionModel]] = {}

    def register(self, name: str, cls: Type[BasePredictionModel]):
        self._models[name.lower().strip()] = cls
        logger.info(f"[IPE REGISTRY] Registered predictive GNN: {name}")

    def get(self, name: str) -> BasePredictionModel:
        name_clean = name.lower().strip()
        if name_clean not in self._models:
            raise KeyError(f"GNN model '{name}' is not registered in IPE Registry.")
        return self._models[name_clean]()

    def list_models(self) -> Dict[str, Dict[str, Any]]:
        eval_path = "data/benchmarks/graphsage_string_eval.json"
        measured_roc = None
        if os.path.exists(eval_path):
            try:
                with open(eval_path, "r", encoding="utf-8") as f:
                    rep = json.load(f)
                measured_roc = rep.get("standard_split_results", {}).get("gated_dual_sage_gnn", {}).get("roc_auc")
            except Exception:
                pass

        return {
            "graphsage": {
                "name": "GatedDualSAGE (Trained on STRING v12)",
                "status": "active_trained",
                "test_roc_auc": measured_roc,
                "publication": "Hamilton et al., 2017 (Degree-Aware Dual Extension)",
            },
            "gat": {
                "name": "GATv2",
                "status": "experimental_untrained",
                "test_roc_auc": None,
                "publication": "Brody et al., 2022",
            },
            "graph_transformer": {
                "name": "Graph Transformer",
                "status": "experimental_untrained",
                "test_roc_auc": None,
                "publication": "Dwivedi et al., 2021",
            },
            "seal": {
                "name": "SEAL Subgraph Learning",
                "status": "experimental_untrained",
                "test_roc_auc": None,
                "publication": "Zhang et al., 2018",
            },
        }


ipe_registry = ModelRegistry()
