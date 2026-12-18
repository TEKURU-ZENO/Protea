"""
PROTEA Programme 3 — Protein Intelligence 2.0 (PIE 2.0)
Multi-scale protein representations (protein, residue, domain, structural, evolutionary, contextual)
with deterministic biochemical motif/domain scanning and strict checksum provenance.
"""

from __future__ import annotations

import hashlib
import logging
import re
from typing import Any, Dict, List, Optional

import numpy as np

logger = logging.getLogger("ai.protein_intelligence")


_KYTE_DOOLITTLE = {
    "A": 1.8, "C": 2.5, "D": -3.5, "E": -3.5, "F": 2.8,
    "G": -0.4, "H": -3.2, "I": 4.5, "K": -3.9, "L": 3.8,
    "M": 1.9, "N": -3.5, "P": -1.6, "Q": -3.5, "R": -4.5,
    "S": -0.8, "T": -0.7, "V": 4.2, "W": -0.9, "Y": -1.3,
}

_SLIM_PATTERNS: List[Dict[str, str]] = [
    {"motif_id": "LIG_SH3_PxxP", "regex": r"P..P", "description": "Proline-rich SH3 binding motif"},
    {"motif_id": "LIG_14_3_3_Mode1", "regex": r"R..[ST].P", "description": "14-3-3 phospho-Ser/Thr binding motif"},
    {"motif_id": "MOD_PKA_AGC", "regex": r"R[RK].[ST]", "description": "Basophilic AGC/AKT/PKA phosphorylation consensus"},
    {"motif_id": "MOD_PRO_KINASE_MAPK", "regex": r"[ST]P", "description": "Proline-directed MAPK/CDK phosphorylation site"},
    {"motif_id": "LIG_RGD_INTEGRIN", "regex": r"RGD", "description": "Integrin cell-attachment RGD motif"},
    {"motif_id": "DEG_APCC_KEN", "regex": r"KEN", "description": "APC/C destruction KEN box motif"},
]


class DomainMotifAnnotator:
    """Deterministic sequence motif scanner & Pfam domain resolver."""

    def scan_sequence(self, sequence: str, gene_symbol: Optional[str] = None) -> Dict[str, Any]:
        seq = sequence.strip().upper()
        matched_motifs: List[Dict[str, Any]] = []
        for pat in _SLIM_PATTERNS:
            hits = [m.start() + 1 for m in re.finditer(pat["regex"], seq)]
            if hits:
                matched_motifs.append(
                    {
                        "motif_id": pat["motif_id"],
                        "description": pat["description"],
                        "positions_1based": hits[:25],
                        "count": len(hits),
                    }
                )

        n = max(1, len(seq))
        gravy = sum(_KYTE_DOOLITTLE.get(aa, 0.0) for aa in seq) / n
        pos_frac = sum(1 for aa in seq if aa in "KRH") / n
        neg_frac = sum(1 for aa in seq if aa in "DE") / n
        disorder_promoting = sum(1 for aa in seq if aa in "PEQSKGA") / n

        curated_domains: List[Dict[str, Any]] = []
        if gene_symbol:
            from pipelines.data_foundation.registry import data_foundation

            curated_domains = [d.model_dump() for d in data_foundation.get_domains(gene_symbol)]

        return {
            "sequence_length": len(seq),
            "matched_slims": matched_motifs,
            "curated_domains": curated_domains,
            "physicochemical": {
                "gravy_hydropathy": round(gravy, 4),
                "positive_charge_fraction": round(pos_frac, 4),
                "negative_charge_fraction": round(neg_frac, 4),
                "disorder_promoting_fraction": round(disorder_promoting, 4),
            },
        }


class ProteinIntelligence2:
    """
    Stores multi-scale, non-destructive protein representations with explicit
    isoform, sequence SHA-256, and model-version provenance.
    """

    def __init__(self):
        self.annotator = DomainMotifAnnotator()
        self._store: Dict[str, Dict[str, Any]] = {}

    def compute_biochemical_descriptor(self, sequence: str) -> List[float]:
        """Deterministic 24-dim normalized amino-acid composition + physicochemical descriptor."""
        seq = sequence.strip().upper()
        aas = "ACDEFGHIKLMNPQRSTVWY"
        n = float(max(1, len(seq)))
        comp = [seq.count(aa) / n for aa in aas]
        gravy = sum(_KYTE_DOOLITTLE.get(aa, 0.0) for aa in seq) / n
        net_chg = (seq.count("K") + seq.count("R") - seq.count("D") - seq.count("E")) / n
        aromatic = sum(seq.count(aa) for aa in "FYW") / n
        proline_rich = seq.count("P") / n
        return [round(v, 6) for v in comp + [gravy, net_chg, aromatic, proline_rich]]

    def build_multiscale_profile(
        self,
        protein_symbol: str,
        sequence: Optional[str] = None,
        context_vector: Optional[List[float]] = None,
    ) -> Dict[str, Any]:
        from pipelines.data_foundation.registry import data_foundation

        rec = data_foundation.resolve_protein(protein_symbol)
        seq = (sequence or rec.sequence or "").strip().upper()
        if not seq:
            raise ValueError(
                f"No sequence found in Data Foundation for '{protein_symbol}'; supply raw sequence explicitly."
            )

        seq_sha = hashlib.sha256(seq.encode("utf-8")).hexdigest()
        annot = self.annotator.scan_sequence(seq, gene_symbol=rec.gene_symbol)
        biochem_vec = self.compute_biochemical_descriptor(seq)

        # Attach precomputed ESM-2 / GatedDualSAGE node feature if indexed in BIFM (no random vector!)
        esm2_indexed_vec: Optional[List[float]] = None
        interactome_latent: Optional[List[float]] = None
        bifm_lookup_error: Optional[str] = None
        try:
            from ai.bifm import bifm_foundation_model

            sym = rec.gene_symbol
            if bifm_foundation_model.is_live_loaded and sym in bifm_foundation_model.node_to_idx:
                idx = bifm_foundation_model.node_to_idx[sym]
                if bifm_foundation_model.X is not None:
                    esm2_indexed_vec = [round(float(x), 6) for x in bifm_foundation_model.X[idx].cpu().tolist()]
                interactome_latent = bifm_foundation_model.get_protein_embedding(sym).embedding
        except Exception as exc:
            logger.warning("[PIE-2.0] BIFM latent lookup failed for %s: %s", rec.gene_symbol, exc)
            bifm_lookup_error = f"{type(exc).__name__}: {exc}"

        profile = {
            "protein_record": rec.model_dump(),
            "sequence_sha256": seq_sha,
            "annotations": annot,
            "representations": {
                "protein_biochemical_24d": {
                    "dim": len(biochem_vec),
                    "vector": biochem_vec,
                    "model_version": "pie2_biochem_v1",
                },
                "protein_esm2_indexed": {
                    "available": esm2_indexed_vec is not None,
                    "dim": len(esm2_indexed_vec) if esm2_indexed_vec else 0,
                    "model_version": "facebook/esm2_t30_150M_UR50D_cached",
                    "error": bifm_lookup_error,
                },
                "interactome_latent": {
                    "available": interactome_latent is not None,
                    "dim": len(interactome_latent) if interactome_latent else 0,
                    "vector": interactome_latent,
                    "model_version": "GatedDualSAGE_STRING_v1",
                },
                "domain_motif_profile": {
                    "domain_count": len(annot["curated_domains"]),
                    "slim_count": sum(m["count"] for m in annot["matched_slims"]),
                },
                "contextual_representation": {
                    "available": context_vector is not None,
                    "vector": context_vector,
                },
            },
        }
        self._store[f"{rec.gene_symbol}:{seq_sha[:12]}"] = profile
        return profile


pie_v2 = ProteinIntelligence2()
