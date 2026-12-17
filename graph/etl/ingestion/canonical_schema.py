from typing import List, Dict, Any, Optional


class CanonicalInteraction:
    """Canonical biological interaction record preserving source-native score semantics and provenance."""

    def __init__(
        self,
        protein_a: str,  # UniProt or canonical symbol
        protein_b: str,
        combined_score: float,
        experimental_score: float = 0.0,
        computational_score: float = 0.0,
        literature_score: float = 0.0,
        structural_score: float = 0.0,
        detection_methods: Optional[List[str]] = None,
        source_databases: Optional[List[str]] = None,
        publications: Optional[List[str]] = None,
        organism: str = "9606",
        tissues: Optional[List[str]] = None,
        raw_scores: Optional[Dict[str, float]] = None,
        interaction_category: str = "unspecified",  # physical_association | functional_association | genetic
        score_semantics: str = "source_native_normalized",
        per_source_scores: Optional[Dict[str, float]] = None,
        independence_groups: Optional[List[str]] = None,
    ):
        self.protein_a = protein_a
        self.protein_b = protein_b
        self.combined_score = combined_score
        self.experimental_score = experimental_score
        self.computational_score = computational_score
        self.literature_score = literature_score
        self.structural_score = structural_score
        self.detection_methods = detection_methods or []
        self.source_databases = source_databases or []
        self.publications = publications or []
        self.organism = organism
        self.tissues = tissues or []
        self.raw_scores = raw_scores or {}
        self.interaction_category = interaction_category
        self.score_semantics = score_semantics
        self.per_source_scores = per_source_scores or {
            src: combined_score for src in self.source_databases
        }
        self.independence_groups = independence_groups or list(self.source_databases)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "protein_a": self.protein_a,
            "protein_b": self.protein_b,
            "combined_score": self.combined_score,
            "experimental_score": self.experimental_score,
            "computational_score": self.computational_score,
            "literature_score": self.literature_score,
            "structural_score": self.structural_score,
            "detection_methods": self.detection_methods,
            "source_databases": self.source_databases,
            "publications": self.publications,
            "organism": self.organism,
            "tissues": self.tissues,
            "raw_scores": self.raw_scores,
            "interaction_category": self.interaction_category,
            "score_semantics": self.score_semantics,
            "per_source_scores": self.per_source_scores,
            "independence_groups": self.independence_groups,
        }
