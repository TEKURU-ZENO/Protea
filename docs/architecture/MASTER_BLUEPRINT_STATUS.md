# PROTEA Master Blueprint — Implementation, Governance & Benchmark Status (SCIV-15)

## 1. Platform Overview & Honest Maturity Tiers

PROTEA integrates 12 core biological engines, 6 frontier capabilities (`C1`–`C6`), the 10-module Protein Interaction Modelling portfolio (`PIM-1`–`PIM-10`), canonical contracts (`packages/biological_contracts`), durable BIEL execution (`services/api/biological_execution`), `/api/v1/platform/*` endpoints, and the 7-Workspace Discovery UI (`apps/web/components/MasterDiscoveryWorkbench.tsx`).

Each model is tracked in the durable SQLite `L0`–`L4` Governance Registry (`ai/bifm/governance.py`):

| Model / Module                                     | Path                                                                                                                                | Maturity Level                        | Methodology & Scope                                                                                                                      |
| -------------------------------------------------- | ----------------------------------------------------------------------------------------------------------------------------------- | ------------------------------------- | ---------------------------------------------------------------------------------------------------------------------------------------- |
| Specialist `GatedDualSAGE` (`graphsage_string_v1`) | `ai/bifm/model.py`                                                                                                                  | **L2** (`Scientifically Benchmarked`) | Trained & temperature-calibrated PyTorch Geometric GNN on 2,000-protein human STRING subgraph + ESM-2 features                           |
| `CAIE` (`caie_context_interactome_v1`)             | `ai/context_interactome/engine.py`                                                                                                  | **L1** (`Technically Verified`)       | Rule-based biological prior overlay on tissue, localization, abundance, PTM, treatment (awaiting tissue-disjoint dataset for L2+)        |
| `UnifiedBIFMv2` (`unified_bifm_fusion_v2`)         | `ai/bifm/unified_foundation.py`                                                                                                     | **L0** (`Prototype`)                  | Cross-modal shared/private PyTorch fusion encoder + self-supervised step (`untrained_architecture_prototype`; preserves `GatedDualSAGE`) |
| `SAII`, `CPIE`, `SBI`, `EDALE`, `PIM-1..10`        | `ai/structure_intelligence/`, `ai/causal_perturbation/`, `ai/spatiotemporal/`, `ai/experimental_design/`, `ai/protein_interaction/` | **L1** (`Technically Verified`)       | Connected via BIEL & `platform_v2`; prototype benchmarks explicitly tagged `prototype_engineering_benchmark`                             |

---

## 2. P0 Remediation & P1 Benchmark Registry Implemented

- **P0-01**: Silent `"TP53"` fallback removed from `services/api/biological_execution/workflows/__init__.py`; unindexed queries without `protein_b` raise HTTP 400.
- **P0-02/P0-03**: `.github/workflows/backend.yml` pins `"torch>=2.6,<2.15"` so `torch-geometric` initializes cleanly; full backend pytest suite passes in isolated `uv` CI env.
- **P0-04/P0-05/P0-06**: Heuristic rules, synthetic catalogues, and untrained fusion prototypes carry explicit `inference_methodology`, `training_status`, and `evidence_tier="prototype_engineering_benchmark"` (`independent_biological_validation=false`).
- **P0-07**: Documentation refreshed to relative links and current commit/count metadata.
- **P0-08**: Replaced Python built-in `hash()` with deterministic SHA-256 digests in `UnifiedBIFMv2` and `VariantAnnotator`.
- **P0-09**: Replaced silent exception swallowing in `CAIE`, `PIM-1`, and `PIE 2.0` with structured logging and explicit error fields.
- **P0-10**: `cpie_engine.build_causal_scm()` admits only explicit directed signaling relations (`ACTIVATES`, `INHIBITS`, `REGULATES`) or `directed_causal=True` cascade steps.
- **Section 13 Durable Governance**: `ModelGovernanceRegistry` persists events in SQLite, blocks synthetic/prototype promotion to `L2+` and uncalibrated models to `L3+`, and supports `rollback_maturity()`.
- **P1 Benchmark Registry & Disjoint Splits**: Added `benchmarks/registry/{datasets,tasks,splits,metrics,baselines}.yaml` and `benchmarks/split_policy.py` (isoform canonicalization + Pfam/sequence-cluster disjoint splitting + Section 8.4 `BenchmarkManifest`).
