"""
PROTEA Phase 1 — Reproducible Biological Dataset Loader & Manifest Generator
Resolves Human, Mouse, and Yeast STRING v12 interactomes and sub-evidence channels
with SHA-256 checksums, isoform normalization, and deduplication.
"""

from __future__ import annotations

import datetime
import hashlib
import json
import os
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple

import torch

from benchmarks.split_policy import normalize_protein_identity


@dataclass
class InteractomeDatasetBundle:
    dataset_id: str
    species_taxid: int
    version: str
    license: str
    proteins: List[str]
    node_to_idx: Dict[str, int]
    embeddings: torch.Tensor
    sequences: Dict[str, str]
    positive_edges: List[Tuple[int, int]]
    edge_scores: List[float]
    manifest_sha256: str
    source_path: str


def _sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


class BenchmarkDatasetLoader:
    """Loads real tracked biological datasets and generates immutable dataset manifests."""

    GRAPH_PATHS = {
        9606: ("STRING_v12_Human_2000", "data/string/processed_string_graph.pt", "CC-BY-4.0"),
        10090: ("STRING_v12_Mouse_1000", "data/string/processed_mouse_string_graph.pt", "CC-BY-4.0"),
        4932: ("STRING_v12_Yeast_1000", "data/string/processed_yeast_string_graph.pt", "CC-BY-4.0"),
    }

    def load_species_interactome(self, species_taxid: int = 9606) -> InteractomeDatasetBundle:
        if species_taxid not in self.GRAPH_PATHS:
            raise ValueError(f"Unsupported species_taxid {species_taxid}; available: {list(self.GRAPH_PATHS.keys())}")
        ds_id, path, lic = self.GRAPH_PATHS[species_taxid]
        if not os.path.exists(path):
            raise FileNotFoundError(f"Required biological dataset missing at {path}")

        data = torch.load(path, map_location="cpu", weights_only=True)
        raw_proteins = list(data["proteins"])
        proteins = [normalize_protein_identity(str(p)) for p in raw_proteins]
        node_to_idx = {p: i for i, p in enumerate(proteins)}

        raw_seqs = data.get("sequences", {})
        if isinstance(raw_seqs, dict):
            sequences = {normalize_protein_identity(k): str(v) for k, v in raw_seqs.items()}
        elif isinstance(raw_seqs, (list, tuple)):
            sequences = {proteins[i]: str(raw_seqs[i]) for i in range(min(len(proteins), len(raw_seqs)))}
        else:
            sequences = {}

        # Deduplicate & canonicalize undirected pairs (u < v)
        seen = set()
        pos_edges: List[Tuple[int, int]] = []
        raw_scores = data.get("edge_scores", [])
        scores: List[float] = []
        is_score_dict = isinstance(raw_scores, dict)
        for idx, (u, v) in enumerate(data["pos_edges"]):
            a, b = min(int(u), int(v)), max(int(u), int(v))
            if a == b or (a, b) in seen:
                continue
            seen.add((a, b))
            pos_edges.append((a, b))
            if is_score_dict:
                sc = raw_scores.get((int(u), int(v)), raw_scores.get((a, b), 0.700))
                scores.append(float(sc))
            else:
                scores.append(float(raw_scores[idx]) if idx < len(raw_scores) else 0.700)

        digest = _sha256_file(path)
        return InteractomeDatasetBundle(
            dataset_id=ds_id,
            species_taxid=species_taxid,
            version="STRING_v12.0",
            license=lic,
            proteins=proteins,
            node_to_idx=node_to_idx,
            embeddings=data["x"].float(),
            sequences=sequences,
            positive_edges=pos_edges,
            edge_scores=scores,
            manifest_sha256=digest,
            source_path=path,
        )

    def load_human_evidence_channels(
        self, path: str = "data/string/string_human_ppi_raw.json"
    ) -> List[Dict[str, Any]]:
        """Loads sub-evidence STRING records preserving escore (experimental) vs ascore (co-expression) separation."""
        if not os.path.exists(path):
            raise FileNotFoundError(f"Missing sub-evidence STRING JSON at {path}")
        with open(path, "r", encoding="utf-8") as f:
            records = json.load(f)
        out: List[Dict[str, Any]] = []
        for r in records:
            pa = normalize_protein_identity(r.get("preferredName_A", ""))
            pb = normalize_protein_identity(r.get("preferredName_B", ""))
            if not pa or not pb or pa == pb:
                continue
            out.append(
                {
                    "protein_a": min(pa, pb),
                    "protein_b": max(pa, pb),
                    "combined_score": float(r.get("score", 0.0)),
                    "escore_experimental": float(r.get("escore", 0.0)),
                    "dscore_database": float(r.get("dscore", 0.0)),
                    "ascore_coexpression": float(r.get("ascore", 0.0)),
                    "tscore_textmining": float(r.get("tscore", 0.0)),
                }
            )
        return out

    def write_immutable_dataset_manifest(
        self, bundle: InteractomeDatasetBundle, output_dir: str = "datasets/manifests"
    ) -> Dict[str, Any]:
        os.makedirs(output_dir, exist_ok=True)
        manifest = {
            "dataset_id": bundle.dataset_id,
            "species_taxid": bundle.species_taxid,
            "version": bundle.version,
            "license": bundle.license,
            "source_path": bundle.source_path,
            "file_sha256": bundle.manifest_sha256,
            "protein_count": len(bundle.proteins),
            "unique_positive_edge_count": len(bundle.positive_edges),
            "sequence_coverage_count": sum(1 for p in bundle.proteins if bundle.sequences.get(p)),
            "embedding_dim": int(bundle.embeddings.shape[1]),
            "identifier_normalization": "canonical_uniprot_gene_dedup",
            "recorded_at_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        }
        out_path = os.path.join(output_dir, f"{bundle.dataset_id.lower()}_manifest.json")
        with open(out_path, "w", encoding="utf-8", newline="\n") as f:
            f.write(json.dumps(manifest, indent=2) + "\n")
        return manifest


dataset_loader = BenchmarkDatasetLoader()
