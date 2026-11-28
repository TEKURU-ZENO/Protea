"""
PROTEA Phase 12: Biological Intelligence Foundation Model (BIFM)
Unified biological foundation representation and interactome link prediction engine
grounded in STRING v12 and trained GraphSAGE neural architecture.
"""

from ai.bifm.schema import (
    ProteinEmbedding,
    InteractionPrediction,
    InteractomeNeighbor,
    BIFMEvaluationReport,
    BIFMModelCard
)
from ai.bifm.model import BIFMFoundationModel

# Singleton foundation model instance
bifm_foundation_model = BIFMFoundationModel()

__all__ = [
    "BIFMFoundationModel",
    "bifm_foundation_model",
    "ProteinEmbedding",
    "InteractionPrediction",
    "InteractomeNeighbor",
    "BIFMEvaluationReport",
    "BIFMModelCard"
]
