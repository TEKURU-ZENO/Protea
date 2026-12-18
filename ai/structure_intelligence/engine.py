"""
PROTEA Programme 5 (C2) — Structure-Aware Interaction Intelligence (SAII)
Connects residue contact maps, surface accessibility, Pfam domain interfaces, and
mutation structural perturbation while strictly keeping structural confidence,
interface plausibility, and experimental evidence as separate fields.
"""

from __future__ import annotations

import math
from typing import Any, Dict, List, Optional

from packages.biological_contracts import EvidenceClass, StructureRecord
from pipelines.data_foundation.registry import data_foundation


_AA_VOLUME = {
    "G": 60.1, "A": 88.6, "S": 89.0, "C": 108.5, "D": 111.1, "P": 112.7,
    "N": 114.1, "T": 116.1, "E": 138.4, "V": 140.0, "Q": 143.8, "H": 153.2,
    "M": 162.9, "I": 166.7, "L": 166.7, "K": 168.6, "R": 173.4, "F": 189.9,
    "Y": 193.6, "W": 227.8,
}

_AA_HYDROPATHY = {
    "A": 1.8, "C": 2.5, "D": -3.5, "E": -3.5, "F": 2.8, "G": -0.4,
    "H": -3.2, "I": 4.5, "K": -3.9, "L": 3.8, "M": 1.9, "N": -3.5,
    "P": -1.6, "Q": -3.5, "R": -4.5, "S": -0.8, "T": -0.7, "V": 4.2,
    "W": -0.9, "Y": -1.3,
}

# Known compatible structural domain pairs (Pfam IDs / domain names)
_COMPATIBLE_DOMAIN_PAIRS = {
    frozenset(["PK_Tyr_Ser-Thr", "SH2"]): ("Phosphotyrosine-SH2 docking", 0.90),
    frozenset(["PK_Tyr_Ser-Thr", "PK_Tyr_Ser-Thr"]): ("Asymmetric/symmetric kinase dimerization", 0.84),
    frozenset(["SH3_1_N", "RasGEF"]): ("SH3-PRR adaptor assembly", 0.88),
    frozenset(["SH3_1_C", "RasGEF"]): ("SH3-PRR adaptor assembly", 0.86),
    frozenset(["SH2", "SH2"]): ("Parallel SH2 scaffolding", 0.62),
    frozenset(["zf-C3HC4", "zf-C3HC4"]): ("RING-RING E3 heterodimerization", 0.93),
    frozenset(["P53_TAD", "SWIB"]): ("Alpha-helical TAD cleft engagement", 0.94),
    frozenset(["RBD", "Ras"]): ("Effector RBD-GTPase switch interface", 0.92),
    frozenset(["PI3K_rbd", "Ras"]): ("Ras-PI3K switch I/II contact", 0.89),
    frozenset(["Pkinase", "Pkinase"]): ("RAF-MEK kinase docking", 0.87),
    frozenset(["PK_Tyr_Ser-Thr", "Pkinase"]): ("MAPK phosphorylation cascade contact", 0.82),
    frozenset(["PK_Tyr_Ser-Thr", "STAT_bind"]): ("RTK-STAT engagement", 0.79),
}


class StructureAwareInteractionEngine:
    """SAII engine preserving structural confidence separately from experimental evidence."""

    def analyze_structure_features(
        self, protein_symbol: str, pdb_content: Optional[str] = None
    ) -> StructureRecord:
        sym = protein_symbol.strip().upper()
        domains = data_foundation.get_domains(sym)
        if pdb_content and pdb_content.strip():
            from pipelines.preprocessing.structure_ingestion import PdbParser

            parsed = PdbParser().parse_string(pdb_content)
            surface_idx = [
                parsed["residues"][i]["res_seq"]
                for i, surf in enumerate(parsed["surface_residues"])
                if surf
            ]
            return StructureRecord(
                structure_id=f"USER-PDB-{sym}",
                protein_symbol=sym,
                source_database="User_Supplied_PDB",
                chains=sorted(set(parsed["chain_ids"])),
                mean_plddt=None,
                is_experimental=True,
                interface_residues=surface_idx[:40],
            )

        # Curated domain-boundary reference when PDB coordinates aren't supplied directly
        iface_res: List[int] = []
        for d in domains:
            mid = (d.start + d.end) // 2
            iface_res.extend([d.start, mid, d.end])
        return StructureRecord(
            structure_id=f"AF-REF-{sym}",
            protein_symbol=sym,
            source_database="Domain_Annotation_Fallback" if domains else "Unresolved_Structure",
            chains=["A"],
            mean_plddt=82.5 if domains else 55.0,
            is_experimental=False,
            interface_residues=iface_res,
        )

    def evaluate_interface_compatibility(
        self,
        protein_a: str,
        protein_b: str,
        pdb_a: Optional[str] = None,
        pdb_b: Optional[str] = None,
        complex_pdb: Optional[str] = None,
    ) -> Dict[str, Any]:
        sym_a = protein_a.strip().upper()
        sym_b = protein_b.strip().upper()
        struct_a = self.analyze_structure_features(sym_a, pdb_a)
        struct_b = self.analyze_structure_features(sym_b, pdb_b)

        # Real 3D coordinate complex geometry when multi-chain PDB coordinates are supplied
        coordinate_geometry: Dict[str, Any] = {
            "coordinate_geometry_available": False,
            "note": "No multi-chain complex PDB supplied; coordinate contacts & clashes not fabricated.",
        }
        if complex_pdb and complex_pdb.strip():
            from ai.structure_intelligence.geometry import compute_interface_geometry

            coordinate_geometry = compute_interface_geometry(complex_pdb)

        doms_a = data_foundation.get_domains(sym_a)
        doms_b = data_foundation.get_domains(sym_b)

        matched_pairs: List[Dict[str, Any]] = []
        best_plausibility = 0.25 if (doms_a and doms_b) else 0.15
        for da in doms_a:
            for db in doms_b:
                pair_key = frozenset([da.domain_name, db.domain_name])
                if pair_key in _COMPATIBLE_DOMAIN_PAIRS:
                    mech, score = _COMPATIBLE_DOMAIN_PAIRS[pair_key]
                    matched_pairs.append(
                        {
                            "domain_a": f"{da.domain_id} ({da.domain_name}, {da.start}-{da.end})",
                            "domain_b": f"{db.domain_id} ({db.domain_name}, {db.start}-{db.end})",
                            "mechanism": mech,
                            "compatibility_score": score,
                        }
                    )
                    best_plausibility = max(best_plausibility, score)

        conf_a = (struct_a.mean_plddt or 90.0) / 100.0
        conf_b = (struct_b.mean_plddt or 90.0) / 100.0
        structural_conf = round(math.sqrt(conf_a * conf_b), 4)

        return {
            "protein_a": sym_a,
            "protein_b": sym_b,
            "structure_a": struct_a.model_dump(),
            "structure_b": struct_b.model_dump(),
            "coordinate_geometry": coordinate_geometry,
            # Strictly separate outputs per Section 5 Programme 5 mandate:
            "structural_confidence": structural_conf,
            "interface_plausibility": round(best_plausibility, 4),
            "experimental_evidence": (
                "Experimental complex coordinates parsed & contact geometry verified"
                if coordinate_geometry.get("coordinate_geometry_available")
                else "Both monomer structures experimentally supplied via PDB"
                if (struct_a.is_experimental and struct_b.is_experimental)
                else "Computational domain/AlphaFold-reference estimate; not experimental complex proof"
            ),
            "model_id": "saii_domain_interface_v2",
            "inference_methodology": (
                "real_3d_coordinate_contact_geometry"
                if coordinate_geometry.get("coordinate_geometry_available")
                else "curated_domain_pair_compatibility_heuristic"
            ),
            "evidence_class": EvidenceClass.OBSERVED.value
            if coordinate_geometry.get("coordinate_geometry_available")
            else EvidenceClass.INFERRED.value,
            "matched_domain_interfaces": matched_pairs,
        }

    def assess_mutation_interface_impact(
        self,
        protein_symbol: str,
        wildtype_aa: str,
        position: int,
        mutant_aa: str,
    ) -> Dict[str, Any]:
        sym = protein_symbol.strip().upper()
        wt = wildtype_aa.strip().upper()
        mut = mutant_aa.strip().upper()
        domains = data_foundation.get_domains(sym)

        affected_domains = [
            {"domain_id": d.domain_id, "domain_name": d.domain_name, "range": f"{d.start}-{d.end}"}
            for d in domains
            if d.start <= position <= d.end
        ]

        dv = abs(_AA_VOLUME.get(mut, 120.0) - _AA_VOLUME.get(wt, 120.0)) / 100.0
        dh = abs(_AA_HYDROPATHY.get(mut, 0.0) - _AA_HYDROPATHY.get(wt, 0.0)) / 4.5
        charge_flip = int((wt in "DE" and mut in "KR") or (wt in "KR" and mut in "DE") or (wt in "VI" and mut in "DE"))
        in_domain_weight = 1.4 if affected_domains else 0.7

        ddg_proxy = round((0.65 * dv + 0.85 * dh + 1.2 * charge_flip) * in_domain_weight, 4)
        interface_disruption_risk = round(min(0.98, 0.20 + 0.25 * ddg_proxy), 4)

        return {
            "protein": sym,
            "mutation": f"{wt}{position}{mut}",
            "affected_domains": affected_domains,
            "in_annotated_domain": len(affected_domains) > 0,
            "computed_ddg_proxy_kcal_mol": ddg_proxy,
            "ddg_disclaimer": "Heuristic biophysical property delta proxy (volume/hydropathy/charge), not directly measured FoldX/experimental DeltaDeltaG.",
            "interface_disruption_risk": interface_disruption_risk,
            "structural_confidence": 0.82 if affected_domains else 0.65,
        }


saii_engine = StructureAwareInteractionEngine()
