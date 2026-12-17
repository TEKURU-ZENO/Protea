"""
PROTEA Phase 12: Biological Intelligence Foundation Model (BIFM) - Schemas
Clean, production-grade schema contracts for the real BIFM interactome foundation task:
- Protein latent representations (64-dim GatedDualSAGE + ESM-2)
- Pairwise link prediction & functional association
- Interactome candidate discovery & latent similarity ranking
- Genuine STRING v12 test split evaluation & multi-regime baseline comparison
- Foundation model card & provenance
"""

from __future__ import annotations
import datetime
from dataclasses import dataclass, field, asdict
from typing import Dict, List, Any, Optional


@dataclass
class ProteinEmbedding:
    """Continuous biological latent representation for a protein in the interactome."""
    protein_symbol: str
    embedding: List[float]
    dim: int = 64
    model_name: str = "GatedDualSAGE_STRING_v1"
    provenance: str = "STRING_v12_genuine"
    created_at: str = field(default_factory=lambda: datetime.datetime.now(datetime.timezone.utc).isoformat())

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> ProteinEmbedding:
        return cls(**{k: v for k, v in data.items() if k in cls.__dataclass_fields__})


@dataclass
class InteractionPrediction:
    """Pairwise functional/physical interaction prediction from trained foundation model."""
    protein_a: str
    protein_b: str
    link_probability: float
    is_interacting: bool
    ground_truth_in_string: bool
    confidence_tier: str
    raw_logit: float = 0.0
    raw_probability: float = 0.0
    raw_score: float = 0.0
    calibrated_score: Optional[float] = None
    is_calibrated: bool = False
    score_type: str = "uncalibrated_model_score"
    calibration_method: Optional[str] = None
    model_backend: str = "GatedDualSAGE_STRING_v12_genuine"
    interaction_type_status: str = "not_independently_trained"
    interaction_types: Dict[str, float] = field(default_factory=dict)
    provenance_tier: str = "predicted_foundation_link"

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> InteractionPrediction:
        return cls(**{k: v for k, v in data.items() if k in cls.__dataclass_fields__})


@dataclass
class InteractomeNeighbor:
    """Candidate interacting partner ranked in foundation latent representation space."""
    protein_symbol: str
    cosine_similarity: float
    is_string_edge: bool
    rank: int

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class BIFMEvaluationReport:
    """Empirical evaluation report measured on genuine held-out test split."""
    model_id: str
    dataset: str
    node_count: int
    edge_count: int
    test_roc_auc: float
    test_pr_auc: float
    test_f1: float
    test_accuracy: float
    delta_roc_auc_vs_logistic: Optional[float] = None
    delta_pr_auc_vs_logistic: Optional[float] = None
    baseline_comparison: Dict[str, Any] = field(default_factory=dict)
    stratified_topology: Dict[str, Any] = field(default_factory=dict)
    cold_start_inductive: Dict[str, Any] = field(default_factory=dict)
    cross_species_evaluation: Dict[str, Any] = field(default_factory=dict)
    status: str = "PASSED"
    evaluation_type: str = "genuine_test_split_evaluation"
    evaluated_at: str = field(default_factory=lambda: datetime.datetime.now(datetime.timezone.utc).isoformat())

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> BIFMEvaluationReport:
        return cls(**{k: v for k, v in data.items() if k in cls.__dataclass_fields__})


@dataclass
class BIFMModelCard:
    """Truthful model card documenting architecture, training data, and empirical metrics."""
    model_id: str = "graphsage_string_v1"
    model_name: str = "PROTEA Biological Foundation Model (BIFM) - Interactome Transfer"
    version: str = "2.1.0"
    architecture: str = "GatedDualSAGE (2-layer SAGEConv mean aggregation + ESM-2 adaptive gating + symmetrical link MLP)"
    input_features: str = "ESM-2 150M sequence representations (640-dim)"
    training_graph: str = "STRING v12 Homo sapiens (2,000 proteins, 49,599 high-confidence physical interactions)"
    latent_dim: int = 64
    measured_metrics: Dict[str, float] = field(default_factory=dict)
    baseline_comparison: Dict[str, Any] = field(default_factory=dict)
    stratified_topology: Dict[str, Any] = field(default_factory=dict)
    cold_start_inductive: Dict[str, Any] = field(default_factory=dict)
    cross_species_evaluation: Dict[str, Any] = field(default_factory=dict)
    status: str = "PRODUCTION_CHECKPOINT_LOADED"
    safety_disclosure: str = (
        "PROTEA Foundation Model Disclaimer: Predictions represent in-silico computational hypotheses "
        "derived from GatedDualSAGE link prediction on STRING v12 and ESM-2 sequence embeddings. "
        "Intended strictly for scientific research and prioritization."
    )

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)
