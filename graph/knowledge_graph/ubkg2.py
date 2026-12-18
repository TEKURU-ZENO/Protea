"""
PROTEA Programme 2 — Universal Biological Knowledge Graph 2.0 (UBKG 2.0)
Evidence-aware, context-aware, versioned biological knowledge graph supporting:
- Typed biological entities & 16 biological relationship types
- Separate physical vs functional graph projections
- Tissue / cell-type context projections
- Variant-specific non-destructive branches
- Temporal graph snapshots G_t
- Contradiction tracking
"""

from __future__ import annotations

import copy
import datetime
import json
import os
from collections import defaultdict
from typing import Any, Dict, List, Optional, Set, Tuple

from packages.biological_contracts import EvidenceClass, InteractionCategory


ENTITY_TYPES: Set[str] = {
    "Gene",
    "Protein",
    "ProteinIsoform",
    "Domain",
    "Motif",
    "Residue",
    "Variant",
    "ProteinComplex",
    "Interaction",
    "Pathway",
    "BiologicalProcess",
    "CellType",
    "Tissue",
    "Disease",
    "Drug",
    "Experiment",
    "Dataset",
    "EvidenceRecord",
    "BiologicalContext",
}

RELATIONSHIP_TYPES: Set[str] = {
    "ENCODES",
    "HAS_ISOFORM",
    "CONTAINS_DOMAIN",
    "CONTAINS_MOTIF",
    "HAS_VARIANT",
    "INTERACTS_PHYSICALLY_WITH",
    "FUNCTIONALLY_ASSOCIATED_WITH",
    "MEMBER_OF_COMPLEX",
    "CATALYSES",
    "REGULATES",
    "INHIBITS",
    "ACTIVATES",
    "LOCALIZED_IN",
    "EXPRESSED_IN",
    "PERTURBED_BY",
    "PARTICIPATES_IN_PATHWAY",
}


class UBKGv2Graph:
    """In-memory + exportable typed knowledge graph backing PROTEA Programme 2."""

    def __init__(self):
        self.nodes: Dict[str, Dict[str, Any]] = {}
        self.edges: List[Dict[str, Any]] = []
        self.contradictions: List[Dict[str, Any]] = []
        self.version: str = "ubkg_v2.0"
        self._seeded: bool = False
        self._seed_canonical_knowledge()

    def add_node(self, node_id: str, entity_type: str, attributes: Optional[Dict[str, Any]] = None) -> None:
        if entity_type not in ENTITY_TYPES:
            raise ValueError(f"Unsupported UBKG entity type '{entity_type}'.")
        self.nodes[node_id] = {
            "node_id": node_id,
            "entity_type": entity_type,
            "attributes": attributes or {},
        }

    def add_edge(
        self,
        source: str,
        target: str,
        relation: str,
        interaction_category: InteractionCategory = InteractionCategory.PHYSICAL_BINARY_PPI,
        evidence_class: EvidenceClass = EvidenceClass.CURATED,
        source_database: str = "Reactome",
        assay: str = "curated_signaling",
        species: str = "Homo sapiens",
        context: Optional[Dict[str, Any]] = None,
        confidence: float = 0.90,
        sign: int = 1,
        timepoint: Optional[float] = None,
        dataset_version: str = "2026.12",
        directed_causal: Optional[bool] = None,
    ) -> Dict[str, Any]:
        if relation not in RELATIONSHIP_TYPES:
            raise ValueError(f"Unsupported UBKG relation type '{relation}'.")
        is_causal = (
            directed_causal
            if directed_causal is not None
            else (relation in ("ACTIVATES", "INHIBITS", "REGULATES"))
        )
        edge = {
            "source": source,
            "target": target,
            "relation": relation,
            "interaction_category": interaction_category.value,
            "evidence": {
                "source": source_database,
                "evidence_class": evidence_class.value,
                "assay": assay,
                "species": species,
                "context": context or {},
                "confidence": float(confidence),
                "dataset_version": dataset_version,
            },
            "sign": sign,
            "directed_causal": bool(is_causal),
            "timepoint": timepoint,
        }
        # Track sign contradictions between curated/experimental regulatory edges
        for existing in self.edges:
            if (
                existing["source"] == source
                and existing["target"] == target
                and existing["relation"] in ("ACTIVATES", "INHIBITS", "REGULATES")
                and relation in ("ACTIVATES", "INHIBITS", "REGULATES")
                and existing["sign"] != sign
            ):
                self.contradictions.append(
                    {
                        "source": source,
                        "target": target,
                        "existing_relation": existing["relation"],
                        "conflicting_relation": relation,
                        "sources": [existing["evidence"]["source"], source_database],
                    }
                )
        self.edges.append(edge)
        return edge

    def _seed_canonical_knowledge(self) -> None:
        if self._seeded:
            return
        from pipelines.data_foundation.registry import data_foundation
        from ai.pathway_intelligence.ingestion.reactome import ReactomeAdapter

        # Register proteins, isoforms, domains, complexes, tissues
        for sym, meta in data_foundation._CURATED_PROTEINS.items():
            self.add_node(sym, "Protein", {"uniprot": meta.get("uniprot"), "compartments": meta.get("compartments", [])})
            for iso in meta.get("isoforms", []):
                self.add_node(iso, "ProteinIsoform", {"parent_protein": sym})
                self.add_edge(sym, iso, "HAS_ISOFORM", InteractionCategory.FUNCTIONAL_ASSOCIATION, EvidenceClass.CURATED, "UniProt")
            for dom in meta.get("domains", []):
                did = f"{dom['domain_id']}:{dom['name']}"
                self.add_node(did, "Domain", dom)
                self.add_edge(sym, did, "CONTAINS_DOMAIN", InteractionCategory.DOMAIN_MEDIATED, EvidenceClass.CURATED, "Pfam")
            for t in meta.get("tissues", []):
                self.add_node(f"tissue:{t}", "Tissue", {"name": t})
                self.add_edge(sym, f"tissue:{t}", "EXPRESSED_IN", InteractionCategory.FUNCTIONAL_ASSOCIATION, EvidenceClass.CURATED, "HPA", context={"tissue": t})

        # Add Reactome signaling edges with proper biological signs & physical vs regulatory distinction
        reactome = ReactomeAdapter()
        for pw_id in ["R-HSA-5683057", "R-HSA-1257604", "R-HSA-109581", "R-HSA-69278", "R-HSA-73894"]:
            pw = reactome.get_pathway(pw_id)
            self.add_node(pw_id, "Pathway", {"name": pw["name"]})
            for prot in pw.get("proteins", []):
                if prot not in self.nodes:
                    self.add_node(prot, "Protein", {})
                self.add_edge(prot, pw_id, "PARTICIPATES_IN_PATHWAY", InteractionCategory.FUNCTIONAL_ASSOCIATION, EvidenceClass.CURATED, "Reactome")
            for rxn in pw.get("reactions", []):
                rtype = rxn["type"]
                rel = (
                    "INHIBITS"
                    if rtype == "inhibits"
                    else "ACTIVATES"
                    if rtype in ("activates", "phosphorylates", "cleaves", "translocates")
                    else "INTERACTS_PHYSICALLY_WITH"
                )
                cat = (
                    InteractionCategory.ENZYME_SUBSTRATE
                    if rtype in ("phosphorylates", "cleaves")
                    else InteractionCategory.CO_COMPLEX_ASSOCIATION
                    if rtype == "complex_formation"
                    else InteractionCategory.PHYSICAL_BINARY_PPI
                )
                sign = -1 if rtype == "inhibits" else 1
                self.add_edge(
                    rxn["source"],
                    rxn["target"],
                    rel,
                    interaction_category=cat,
                    evidence_class=EvidenceClass.CURATED,
                    source_database="Reactome",
                    assay="curated_pathway",
                    context={"pathway_id": pw_id},
                    sign=sign,
                    directed_causal=True,
                )

        # Register complexes
        for cpx in data_foundation._CURATED_COMPLEXES:
            cid = cpx["complex_id"]
            self.add_node(cid, "ProteinComplex", cpx)
            for sub in cpx["subunits"]:
                self.add_edge(sub, cid, "MEMBER_OF_COMPLEX", InteractionCategory.CO_COMPLEX_ASSOCIATION, EvidenceClass.CURATED, cpx["source_database"])

        # Add known EGFR resistance / compensation link (ERBB3 bypass & EGFR-STAT3)
        self.add_edge("EGFR", "STAT3", "ACTIVATES", InteractionCategory.ENZYME_SUBSTRATE, EvidenceClass.CURATED, "IntAct/Reactome", context={"tissue": "Lung"})
        self.add_edge("ERBB3", "PIK3CA", "ACTIVATES", InteractionCategory.PTM_DEPENDENT, EvidenceClass.CURATED, "Reactome/BioGRID", context={"tissue": "Lung", "condition": "EGFR_TKI_resistance"})
        self.add_edge("EGFR", "ERBB3", "INTERACTS_PHYSICALLY_WITH", InteractionCategory.PHYSICAL_BINARY_PPI, EvidenceClass.CURATED, "BioGRID/IntAct", context={"tissue": "Lung"})

        self._seeded = True

    def project_physical_graph(self) -> List[Dict[str, Any]]:
        """Separates physical interactions from functional/pathway/expression associations."""
        phys_relations = {"INTERACTS_PHYSICALLY_WITH", "MEMBER_OF_COMPLEX"}
        phys_cats = {
            InteractionCategory.PHYSICAL_BINARY_PPI.value,
            InteractionCategory.CO_COMPLEX_ASSOCIATION.value,
            InteractionCategory.ENZYME_SUBSTRATE.value,
            InteractionCategory.DOMAIN_MEDIATED.value,
        }
        return [
            e
            for e in self.edges
            if e["relation"] in phys_relations
            or (
                e["interaction_category"] in phys_cats
                and e["relation"] in ("ACTIVATES", "INHIBITS", "REGULATES")
            )
        ]

    def project_functional_graph(self) -> List[Dict[str, Any]]:
        return [
            e
            for e in self.edges
            if e["interaction_category"] == InteractionCategory.FUNCTIONAL_ASSOCIATION.value
            or e["relation"] in ("PARTICIPATES_IN_PATHWAY", "REGULATES", "ACTIVATES", "INHIBITS")
        ]

    def project_context_subgraph(self, tissue: Optional[str] = None, condition: Optional[str] = None) -> Dict[str, Any]:
        """Filters protein interaction and signaling edges applicable under a biological context."""
        t_low = tissue.lower() if tissue else None
        c_low = condition.lower() if condition else None
        active_proteins: Set[str] = set()
        for node_id, nd in self.nodes.items():
            if nd["entity_type"] != "Protein":
                continue
            attrs = nd["attributes"]
            if t_low:
                # Check tissue expression edge or protein compartment/tissue metadata
                expressed = any(
                    e["source"] == node_id
                    and e["relation"] == "EXPRESSED_IN"
                    and (e["evidence"]["context"].get("tissue", "").lower() in (t_low, "ubiquitous"))
                    for e in self.edges
                )
                if not expressed and "tissues" not in attrs:
                    expressed = True  # unannotated pathway node retained unless tissue metadata excludes it
                if expressed:
                    active_proteins.add(node_id)
            else:
                active_proteins.add(node_id)

        filtered_edges = []
        for e in self.edges:
            if e["source"] in active_proteins and e["target"] in active_proteins:
                ctx = e["evidence"].get("context", {})
                if c_low and ctx.get("condition") and ctx.get("condition").lower() != c_low:
                    continue
                filtered_edges.append(e)

        return {
            "context": {"tissue": tissue, "condition": condition},
            "active_proteins": sorted(active_proteins),
            "edges": filtered_edges,
            "physical_edge_count": sum(1 for e in filtered_edges if e["relation"] == "INTERACTS_PHYSICALLY_WITH" or e["interaction_category"] in ("physical_binary_ppi", "enzyme_substrate")),
        }

    def branch_variant_interactome(
        self,
        protein: str,
        variant_label: str,
        disrupted_partners: List[str],
        gained_partners: Optional[List[str]] = None,
    ) -> Dict[str, Any]:
        """
        Creates an immutable mutant graph branch leaving reference edges intact.
        Never overwrites baseline UBKG knowledge.
        """
        ref_edges = [e for e in self.edges if e["source"] == protein or e["target"] == protein]
        branch_edges = copy.deepcopy(ref_edges)
        disrupted_set = {p.upper() for p in disrupted_partners}
        for e in branch_edges:
            other = e["target"] if e["source"] == protein else e["source"]
            if other in disrupted_set:
                e["variant_status"] = f"POTENTIALLY_DISRUPTED_BY_{variant_label}"
                e["evidence"]["evidence_class"] = EvidenceClass.PREDICTED.value
        for gp in gained_partners or []:
            branch_edges.append(
                {
                    "source": protein,
                    "target": gp.upper(),
                    "relation": "INTERACTS_PHYSICALLY_WITH",
                    "interaction_category": InteractionCategory.MUTANT_INTERACTION.value,
                    "variant_status": f"CANDIDATE_GAIN_IN_{variant_label}",
                    "evidence": {
                        "source": "PROTEA_PIM7_Hypothesis",
                        "evidence_class": EvidenceClass.PREDICTED.value,
                        "confidence": 0.60,
                    },
                    "sign": 1,
                }
            )
        return {
            "branch_id": f"ubkg-branch-{protein}-{variant_label}",
            "parent_version": self.version,
            "mutated_protein": protein,
            "variant": variant_label,
            "reference_edges_preserved": True,
            "reference_edge_count": len(ref_edges),
            "branch_edges": branch_edges,
        }

    def temporal_snapshot(self, timepoint: float) -> Dict[str, Any]:
        active = [e for e in self.edges if e.get("timepoint") is None or e.get("timepoint") == timepoint]
        return {
            "snapshot_version": f"{self.version}@t={timepoint}",
            "timepoint": timepoint,
            "edge_count": len(active),
            "edges": active,
        }

    def query_protein_lineage(self, protein: str) -> Dict[str, Any]:
        sym = protein.strip().upper()
        node = self.nodes.get(sym)
        if not node:
            return {"protein": sym, "found": False, "edges": [], "contradictions": []}
        edges = [e for e in self.edges if e["source"] == sym or e["target"] == sym]
        contras = [c for c in self.contradictions if c["source"] == sym or c["target"] == sym]
        return {
            "protein": sym,
            "found": True,
            "node": node,
            "physical_edges": [e for e in self.project_physical_graph() if e["source"] == sym or e["target"] == sym],
            "functional_edges": [e for e in self.project_functional_graph() if e["source"] == sym or e["target"] == sym],
            "all_edges_count": len(edges),
            "contradictions": contras,
        }


ubkg_v2 = UBKGv2Graph()
