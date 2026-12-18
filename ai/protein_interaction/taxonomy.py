"""
PROTEA Section 3.1 — Protein Interaction Taxonomy
Enforces strict separation across 12 distinct biological interaction categories.
"""

from typing import Dict
from packages.biological_contracts import InteractionCategory


INTERACTION_TAXONOMY_SPECS: Dict[str, Dict[str, str]] = {
    InteractionCategory.PHYSICAL_BINARY_PPI.value: {
        "represents": "Direct physical binding contact between two polypeptide chains",
        "modelling_requirement": "Pairwise sequence + structural interface modelling (PIM-1/PIM-3)",
        "provenance_note": "Distinct from co-expression or functional pathway co-membership",
    },
    InteractionCategory.CO_COMPLEX_ASSOCIATION.value: {
        "represents": "Proteins residing within the same stable or dynamic macromolecular assembly",
        "modelling_requirement": "Subunit stoichiometry & clique cohesion modelling (PIM-4)",
        "provenance_note": "Co-complex subunits may interact indirectly via scaffold bridging",
    },
    InteractionCategory.FUNCTIONAL_ASSOCIATION.value: {
        "represents": "Functional or pathway relatedness without requiring physical contact",
        "modelling_requirement": "Network propagation & pathway co-enrichment modelling",
        "provenance_note": "Never label as direct physical binary binding",
    },
    InteractionCategory.ENZYME_SUBSTRATE.value: {
        "represents": "Directed catalytic modification (phosphorylation, ubiquitination, proteolysis)",
        "modelling_requirement": "Active-site motif + PTM consensus sequence modelling (PIM-2/PIM-6)",
        "provenance_note": "Directed edge from catalytic enzyme to modified substrate",
    },
    InteractionCategory.RECEPTOR_LIGAND.value: {
        "represents": "Extracellular or transmembrane ligand engagement driving signal transduction",
        "modelling_requirement": "Interface complementarity + quantitative affinity bounds (PIM-3/PIM-5)",
        "provenance_note": "Requires compatible extracellular/membrane localization context",
    },
    InteractionCategory.TRANSIENT_INTERACTION.value: {
        "represents": "Short-lived conditional complex (e.g. kinase-substrate, signaling adaptor)",
        "modelling_requirement": "PTM state & temporal context conditioning (PIM-6/PIM-8/PIM-9)",
        "provenance_note": "Often missed by harsh affinity purification protocols",
    },
    InteractionCategory.STABLE_INTERACTION.value: {
        "represents": "Persistent structural or stoichiometric complex association",
        "modelling_requirement": "Complex stability & conserved structural core modelling",
        "provenance_note": "High cross-species interface conservation typical",
    },
    InteractionCategory.DOMAIN_MEDIATED.value: {
        "represents": "Physical binding driven by modular folded domain pairs (e.g. SH3, SH2, RING)",
        "modelling_requirement": "Domain-domain compatibility matrices (PIM-2)",
        "provenance_note": "Provides mechanistic binding-region explanation",
    },
    InteractionCategory.MOTIF_MEDIATED.value: {
        "represents": "Short linear motif (SLiM) engagement within disordered regions",
        "modelling_requirement": "SLiM regex + disorder region scanning (PIM-2)",
        "provenance_note": "Sensitive to point mutations and local PTMs",
    },
    InteractionCategory.PTM_DEPENDENT.value: {
        "represents": "Interaction gated by phosphorylation, ubiquitination, or other PTM state",
        "modelling_requirement": "PTM-state conditional probability P(A<->B | PTM) (PIM-6)",
        "provenance_note": "Unmodified basal state cannot predict PTM-gated recruitment",
    },
    InteractionCategory.MUTANT_INTERACTION.value: {
        "represents": "Interaction gained, weakened, or lost relative to wildtype upon sequence variant",
        "modelling_requirement": "Reference-vs-mutant calibrated rewiring delta_I (PIM-7)",
        "provenance_note": "Requires non-destructive variant graph branch",
    },
    InteractionCategory.ALLOSTERIC_INTERACTION.value: {
        "represents": "Distal conformational coupling altering activity or binding affinity",
        "modelling_requirement": "Structural dynamics & mutational sensitivity propagation",
        "provenance_note": "Mechanistic hypothesis unless resolved by structure/MD",
    },
}
