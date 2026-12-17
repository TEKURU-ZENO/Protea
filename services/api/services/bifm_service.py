"""
PROTEA Phase 12: Biological Intelligence Foundation Model (BIFM) - Service Layer
"""

from typing import Dict, Any, List, Optional
from ai.bifm import bifm_foundation_model, BIFMFoundationModel


class BIFMService:
    """Singleton service facade for the Biological Intelligence Foundation Model."""

    _instance = None

    def __new__(cls, *args, **kwargs):
        if not cls._instance:
            cls._instance = super(BIFMService, cls).__new__(cls, *args, **kwargs)
            cls._instance._initialized = False
        return cls._instance

    def __init__(self, model: Optional[BIFMFoundationModel] = None):
        if getattr(self, "_initialized", False):
            return
        self.model = model or bifm_foundation_model
        self._initialized = True

    def list_proteins(self) -> List[str]:
        return self.model.list_proteins()

    def get_protein_embedding(
        self, protein_symbol: str, modality: str = "interactome"
    ) -> Dict[str, Any]:
        emb = self.model.get_protein_embedding(protein_symbol, modality=modality)
        return emb.to_dict()

    def encode_entity(
        self,
        entity_id: str,
        entity_type: str = "protein",
        modality: str = "sequence",
        raw_input: Any = None,
        context: Optional[Dict[str, Any]] = None,
        organism_id: str = "9606",
    ) -> Dict[str, Any]:
        if entity_type.lower() != "protein":
            raise NotImplementedError(
                f"Entity type '{entity_type}' is not supported; only 'protein' is implemented."
            )
        emb = self.model.get_protein_embedding(entity_id, modality=modality)
        d = emb.to_dict()
        d["entity_id"] = entity_id
        d["entity_type"] = entity_type
        d["modality"] = modality
        d["organism_id"] = organism_id
        return d

    def predict_interaction(self, protein_a: str, protein_b: str) -> Dict[str, Any]:
        pred = self.model.predict_link(protein_a, protein_b)
        return pred.to_dict()

    def predict(
        self,
        task_name: str,
        entity_id: str,
        partner_id: Optional[str] = None,
        mutation: Optional[str] = None,
        target_taxid: int = 10090,
    ) -> Dict[str, Any]:
        if task_name not in ("protein_interaction", "link_prediction"):
            raise NotImplementedError(
                f"Task '{task_name}' is not supported by the current GatedDualSAGE checkpoint; "
                "supported tasks: ['protein_interaction', 'link_prediction']."
            )
        if not partner_id:
            raise ValueError(
                "'partner_id' is required for protein_interaction prediction."
            )
        pred = self.model.predict_link(entity_id, partner_id)
        res = pred.to_dict()
        res["task_name"] = task_name
        res["entity_id"] = entity_id
        res["partner_id"] = partner_id
        res["safety_disclosure"] = (
            "Scientific Disclaimer: Predictions represent in-silico computational hypotheses "
            "derived from GatedDualSAGE link prediction on STRING v12 and ESM-2 sequence embeddings."
        )
        return res

    def get_interactome_neighbors(
        self, protein_symbol: str, top_k: int = 5
    ) -> List[Dict[str, Any]]:
        neighbors = self.model.find_latent_neighbors(protein_symbol, top_k=top_k)
        return [n.to_dict() for n in neighbors]

    def evaluate_benchmarks(self) -> Dict[str, Any]:
        return self.model.evaluate_test_split().to_dict()

    def run_benchmarks(self) -> Dict[str, Any]:
        return self.evaluate_benchmarks()

    def get_baseline_comparison(self) -> Dict[str, Any]:
        return self.model.get_baseline_comparison()

    def get_cross_species_benchmarks(self) -> Dict[str, Any]:
        return self.model.get_cross_species_benchmarks()

    def get_sciv06_audit(self) -> Dict[str, Any]:
        return self.model.get_sciv06_audit()

    def get_model_card(self, model_id: str = "graphsage_string_v1") -> Dict[str, Any]:
        return self.model.get_model_card(model_id=model_id).to_dict()

    def release_model(
        self, model_id: str, approved_by: str, rationale: str, min_roc_auc: float = 0.90
    ) -> Dict[str, Any]:
        return self.model.promote_model_release(
            model_id=model_id,
            approved_by=approved_by,
            rationale=rationale,
            min_roc_auc=min_roc_auc,
        )
