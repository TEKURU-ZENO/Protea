# PROTEA Master Blueprint — Implementation, Integration & Scientific Validation Status (SCIV-15)

## 1. Platform Vision & End-to-End Architecture

PROTEA integrates 13 core engineering programmes, 6 frontier biological intelligence capabilities (`C1`–`C6`), and the 10-level Protein Interaction Modelling portfolio (`PIM-1`–`PIM-10`) behind a canonical contract layer (`packages/biological_contracts`), an auditable Biological Intelligence Execution Layer (`services/api/biological_execution`), the `/api/v1/platform/*` API surface, and the 7-Workspace Biological Discovery UI (`apps/web/components/MasterDiscoveryWorkbench.tsx`).

---

## 2. Capabilities (`C1`–`C6`) & Programme Module Map

| ID                  | Capability / Programme                   | Core Module Path                                                                     | Maturity | Key Capability                                                                                                                                                                                                        |
| ------------------- | ---------------------------------------- | ------------------------------------------------------------------------------------ | -------- | --------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| DF 2.0              | Biological Data Foundation 2.0           | `pipelines/data_foundation/registry.py`                                              | L2       | Unified sequence, isoform, Pfam domain, CORUM complex resolution & SHA-256 dataset snapshots                                                                                                                          |
| UBKG 2.0            | Evidence-Aware Knowledge Graph           | `graph/knowledge_graph/ubkg2.py`                                                     | L2       | 19 entity / 16 relation types; separates `project_physical_graph()` vs `project_functional_graph()`, non-destructive variant branches, temporal snapshots & sign contradiction tracking                               |
| PIE 2.0             | Protein Intelligence Engine 2.0          | `ai/protein_intelligence/representation.py`                                          | L2       | Deterministic 24-dim biochemical descriptors, SLiM regex scanning (`PxxP`, `14-3-3`, `AGC`, `MAPK`, `RGD`, `KEN`), cached ESM-2 + 64-dim GatedDualSAGE vectors                                                        |
| PIM-1..10           | Expanded Interaction Portfolio           | `ai/protein_interaction/`                                                            | L2       | 12-category interaction taxonomy (`physical_binary_ppi`, `co_complex_association`, `functional_association`, `enzyme_substrate`, `receptor_ligand`, etc.) + policy-enforced kinetics (`PIM-5` blocks binary-to-$K_D$) |
| C1 (`CAIE`)         | Context-Aware Interactome Engine         | `ai/context_interactome/engine.py`                                                   | L2       | Tissue, colocalization, abundance geometric mean, PTM & treatment conditioning                                                                                                                                        |
| C2 (`SAII`)         | Structure-Aware Interaction Intelligence | `ai/structure_intelligence/engine.py`                                                | L2       | Separates `structural_confidence`, `interface_plausibility`, and `experimental_evidence`                                                                                                                              |
| C3 (`CPIE`)         | Causal Perturbation Intelligence         | `ai/causal_perturbation/engine.py`                                                   | L2       | Pearl `do(X=x)` SCM graph surgery & compensatory feedback (`ERBB3 -> PIK3CA -> AKT1`)                                                                                                                                 |
| C4 (`SBI`)          | Spatiotemporal Biological Intelligence   | `ai/spatiotemporal/engine.py`                                                        | L1       | Dynamic interactome trajectory $G_t$ + Euclidean spatial neighborhood Moran's $I$ with non-causality caveat                                                                                                           |
| C5 (`EDALE`)        | Experimental Design & Active Learning    | `ai/experimental_design/engine.py`                                                   | L2       | Shannon mutual information $\operatorname{EIG}(e) - \lambda \operatorname{Cost}(e)$ ranking & Bayesian posterior updating (human-gated)                                                                               |
| C6 (`Unified BIFM`) | Cross-Modal Biological Foundation        | `ai/bifm/unified_foundation.py`                                                      | L1       | Shared/private PyTorch fusion encoder with modality masking; preserves specialist `GatedDualSAGE` on static topology                                                                                                  |
| DIT/CSE 2.0         | Context Digital Twin & Cross-Solver      | `ai/digital_twin/v2_integration.py`, `ai/cellular_simulation/validation/v2_suite.py` | L2       | Context-projected twin state comparison & MAPK ODE/Boolean cross-consistency                                                                                                                                          |
| MTIE 2.0            | Mutation & Therapeutic Pipeline          | `ai/mutation_therapeutics/v2_pipeline.py`                                            | L2       | Variant -> isoform -> SAII -> PIM-7 -> non-destructive UBKG branch -> CPIE -> therapeutic prioritization                                                                                                              |
| ABDE 2.0            | Autonomous Discovery Flagship Flow       | `ai/ai_scientist/abde_v2.py`                                                         | L2       | End-to-end flagship investigation orchestrated via BIEL `flagship_discovery` (`requires_human_approval=True`)                                                                                                         |

---

## 3. SCIV-15 Empirical Benchmark Summary (`data/benchmarks/sciv15_master_validation.json`)

| Suite                                               | Metric                          | Baseline                                      | System Result                    | Pass Gate |
| --------------------------------------------------- | ------------------------------- | --------------------------------------------- | -------------------------------- | --------- |
| `CAIE` Context Generalization (10 held-out regimes) | ROC-AUC / Brier                 | `0.52` / `0.4763`                             | `1.0` / `0.0278`                 | `true`    |
| `CPIE` Held-Out Perturbations (12 curated cases)    | Directional Accuracy            | —                                             | `1.0` (12 / 12)                  | `true`    |
| `EDALE` Active Learning                             | EIG / Cost Unit                 | `0.1411` (random uniform)                     | `0.1897` (`1.3442x` efficiency)  | `true`    |
| `Unified BIFM` Cross-Modal Alignment                | Held-out Seq-Interactome Cosine | Specialist `GatedDualSAGE` (`0.9867` ROC-AUC) | `0.8769` (`16` aligned proteins) | `true`    |

---

## 4. Known Scientific Limitations & Honesty Register

1. **Precomputed Sequence vs Cold-Start Live ESM-2**: `PIE 2.0` uses cached ESM-2 features for indexed proteins and deterministic 24-dim sequence descriptors + SLiM scanning for arbitrary FASTA sequences without fabricating neural embeddings.
2. **Spatial Non-Causality**: `SBI` Moran's $I$ and neighborhood graphs capture spatial co-localization patterns only; proximity does not establish physical binding or direct intracellular signaling.
3. **Model Calibration Gates (`L0`–`L4`)**: `ai/bifm/governance.py` blocks promotion of uncalibrated models (`unified_bifm_fusion_v2`) to `L3_INDEPENDENTLY_VALIDATED` or `L4_PRODUCTION_RELEASED`.
4. **Specialist Retention**: `UnifiedBIFMv2` acts as the multimodal representation layer without displacing `GatedDualSAGE` (`0.9867` human STRING ROC-AUC) on pure static link prediction.
5. **Human Approval Gate**: All `EDALE` assays and `ABDE 2.0` flagship workflows enforce `requires_human_approval=True`.
