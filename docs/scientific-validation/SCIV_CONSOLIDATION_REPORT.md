# PROTEA SCIV-14 & SCIV-15 — Scientific Consolidation, Defect Remediation & Validation Report

- **Updated Baseline SHA**: `e2c6a2b` (`main`, 600 tracked files)
- **Previous Baseline Freeze**: `7adcf122a751d77acc84d3f284de345983481550` (534 tracked files)
- **Scope**: SCIV-14 Integration Consolidation + SCIV-15 P0 Remediation (`P0-01`–`P0-10`), Durable L0–L4 Governance, and P1 Benchmark Registry

---

## 1. Executive Summary & P0 Defects Resolved

### SCIV-14 Blockers Resolved

1. **Single-Pass Calibration**: Exposed distinct `raw_logit`, `raw_probability`, `raw_score`, and `calibrated_score` in [schema.py](../../ai/bifm/schema.py) and [model.py](../../ai/bifm/model.py); removed double calibration in [workflows](../../services/api/biological_execution/workflows/__init__.py).
2. **Honest Sequence-to-GNN Integration**: Implemented `BIFMFoundationModel.predict_link_inductive(...)`; indexed runs record `M1.1_indexed_feature_lookup` (`EvidenceClass.CURATED`).
3. **Zero Random Embedding Fallbacks**: Offline/missing transformer weights raise `ModelUnavailableError` (`HTTP 503` in [protein.py](../../services/api/routers/protein.py)) in [model_manager.py](../../ai/protein_foundation/model_manager.py) and [registry.py](../../ai/protein_foundation/registry.py).
4. **MAPK Workflow Execution**: Replaced missing import with `ModelFactory.create_mapk_cascade_model()` and `ODEDynamicsEngine`.
5. **Human Approval Gate**: Removed `auto_approve_simulation=True`; research pauses at `HUMAN_APPROVAL_PENDING` until `POST /api/v1/research/step` (`user_approved=true`).

### SCIV-15 Remediation (`P0-01`–`P0-10`)

- **`P0-01` (Removed Silent `"TP53"` Fallback)**: [workflows](../../services/api/biological_execution/workflows/__init__.py) no longer substitutes `"TP53"` when no partner or indexed neighbor exists; it raises an explicit `ValueError` (`HTTP 400`).
- **`P0-02` / `P0-03` (Backend CI Root Cause Fixed)**: Reproducing `.github/workflows/backend.yml` via clean `uv` env showed unpinned `torch` installed `2.16.0+cpu`, which removed `torch.jit.script` required by `torch-geometric` (`AttributeError` at pytest collection, exit code 2). Pinned `"torch>=2.6,<2.15"` in [backend.yml](../../.github/workflows/backend.yml).
- **`P0-04` / `P0-05` / `P0-06` (Rule Audit & Prototype Benchmark Honesty)**: Added explicit `inference_methodology`, `training_status`, and `evidence_tier="prototype_engineering_benchmark"` (`independent_biological_validation=false`) across `CAIE`, `SAII`, `SBI`, `CPIE`, `EDALE`, `UnifiedBIFMv2`, and [sciv15_master_validation.json](../../data/benchmarks/sciv15_master_validation.json).
- **`P0-07` (Documentation & Relative Links)**: Removed Windows-local links and stale baseline claims across `docs/`.
- **`P0-08` (Deterministic Context Hashing)**: Replaced built-in `hash()` with SHA-256 in [unified_foundation.py](../../ai/bifm/unified_foundation.py) and [annotator.py](../../ai/mutation_therapeutics/variant/annotator.py).
- **`P0-09` (Explicit Error Surfacing)**: Replaced silent `except Exception: pass` blocks in `CAIE`, `PIM-1`, and `PIE 2.0` with structured logging and explicit error metadata.
- **`P0-10` (Strict Causal Edge Eligibility)**: Restricted `cpie_engine.build_causal_scm()` in [engine.py](../../ai/causal_perturbation/engine.py) and [ubkg2.py](../../graph/knowledge_graph/ubkg2.py) to directed regulatory edges (`ACTIVATES`, `INHIBITS`, `REGULATES`) and explicitly tagged `directed_causal=True` cascade steps.

---

## 2. Repository-Reported Validation Results (Scope Clearly Distinguished)

### 2.1 Empirical Specialist Interaction Benchmark ([sciv06_interaction_audit.json](../../data/benchmarks/sciv06_interaction_audit.json))

- **Human STRING Subgraph (2,000 proteins, `T* = 1.161149`)**: ROC-AUC `0.9867` `[0.9852, 0.9882]`, test ECE `0.0097`; degree-matched hard negatives ROC-AUC `0.9748`.
- **Cross-Species (`4-mer Jaccard` homology check)**: _Mus musculus_ ROC-AUC `0.9992` (580 pos / 580 neg); _Saccharomyces cerevisiae_ ROC-AUC `0.9691` (6,153 pos / 6,153 neg). Full family/sequence-cluster disjoint enforcement implemented in [split_policy.py](../../benchmarks/split_policy.py).

### 2.2 Pathway & Simulation Verification

- [sciv07_pathway_benchmark.json](../../data/benchmarks/sciv07_pathway_benchmark.json): STRING community recovery ARI `0.4835`; ORA gold-standard recovery `1.0`; 14 Reactome cascade directional accuracy `1.0`.
- [sciv10_simulation_validation.json](../../data/benchmarks/sciv10_simulation_validation.json): Goldbeter–Koshland numerical error `1e-06`; RK4 vs LSODA L2 error `0.0`; zero moiety mass drift.

### 2.3 SCIV-15 Prototype Engineering Suite ([sciv15_master_validation.json](../../data/benchmarks/sciv15_master_validation.json))

> **Scope Notice**: The metrics below carry `evidence_tier: "prototype_engineering_benchmark"` (`independent_biological_validation: false`) and verify software contracts and biological prior logic rather than external biological generalization:

- `CAIE` (10 curated context regime cases): `1.0` ROC-AUC / `0.0278` Brier vs `0.52` / `0.4763` static prior.
- `CPIE` (12 curated pathway perturbations): `1.0` directional accuracy.
- `EDALE` (synthetic assay catalogue): `0.1897` EIG/cost vs `0.1411` random mean (`1.3442x`).
- `Unified BIFM` (16-protein probe, untrained fixed-seed encoder): `0.8769` seq-interactome cosine; specialist `GatedDualSAGE` preserved at `0.9867`.
