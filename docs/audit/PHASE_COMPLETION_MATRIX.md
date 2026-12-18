# PROTEA Phase & Work-Package Completion Matrix

- **Baseline Audit Reference**: `08ba10f3e617d7048f75cd47e65b2ea0799f22a5` (`main`)
- **Active Programme**: Six Sequential Completion Work Packages (`WP-01` → `WP-06`)

## Master Finish Programme Status

| Work Package | Scope                                                       | Status          | Primary Verification Artifacts & Notes                                                                                                                                       |
| :----------: | :---------------------------------------------------------- | :-------------- | :--------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
|  **WP-01**   | Benchmark integrity, full-pool BLOSUM62 clustering & SHA    | **Complete**    | Full `459,850`-pair BLOSUM62 + UniProt Pfam clustering (`datasets/manifests/blosum62_homolog_cache.json`), `wp01_cluster_agreement_and_provenance.json`, `scientific.yml` CI |
|  **WP-02**   | PIM-2..7 & SAII real external datasets (PDB, SKEMPI, EBI)   | **In Progress** | External raw datasets fetched & SHA-checked in `datasets/provenance/external_sources_manifest.json` (`skempi_v2.csv`, `complex_portal_9606.tsv.gz`, 16 PDBs)                 |
|  **WP-03**   | CAIE, SBI, CPIE real biological cohorts & perturbation data | **Pending**     | Independent tissue/cell-type, empirical MAPK time-course, and CRISPR/perturbation benchmarks                                                                                 |
|  **WP-04**   | CSE real kinetic fitting & EDALE historical discovery       | **Pending**     | BioModels `BIOMD0000000010` kinetic recovery + chronological cost/regret replay                                                                                              |
|  **WP-05**   | Leakage-free `UnifiedBIFMv2` (training-only interactome)    | **Pending**     | Eliminate full-graph `Z_norm` leakage; train & evaluate inductive + missing-modality + cross-modal retrieval                                                                 |
|  **WP-06**   | BIEL real-input replay, governance hardening & release      | **Pending**     | End-to-end Workflows A–F validation, tamper-evident governance ledger, clean-install reproduction docs                                                                       |

## Engine-by-Engine Status Summary

| Phase | Engine / Capability                         | Current State                  | Remaining Scientific / Engineering Gate                                                           | Test Suite                                                                     |
| :---: | :------------------------------------------ | :----------------------------- | :------------------------------------------------------------------------------------------------ | :----------------------------------------------------------------------------- |
|   1   | **Benchmark Infrastructure & Provenance**   | **Implemented (WP-01)**        | Maintain SHA-256 dataset/prediction manifests; add MMseqs2/CD-HIT when native in Docker/Linux CI  | `tests/backend/test_phases_1_to_11.py`                                         |
|   2   | **Protein Intelligence (PIE / PIM-1)**      | **Implemented (WP-01)**        | Family-disjoint `0.8412` AUROC (`SiamesePairESM2`); validate on external IntAct/BioGRID physicals | `tests/backend/test_protein_engine.py`, `tests/backend/test_phases_1_to_11.py` |
|  3–4  | **SAII / PIM-2–7 Structural & Biophysical** | Partial (WP-02 Target)         | Replace synthetic scripts with downloaded SKEMPI 2.0, Complex Portal 9606, UniProt PTMs, RCSB PDB | `tests/backend/test_phases_1_to_11.py`                                         |
|   5   | **CAIE (Context-Aware Interactome)**        | Partial (WP-03 Target)         | Tissue/compartment/cell-type held-out cohorts via UniProt/HPA/STRING sub-channels                 | `tests/backend/test_master_blueprint.py`                                       |
|   6   | **SBI (Spatiotemporal Intelligence)**       | Partial (WP-03 Target)         | Fit & test against empirical MAPK/perturbation time-courses beyond simulator-generated regimes    | `tests/backend/test_master_blueprint.py`                                       |
|   7   | **CPIE (Causal Perturbation)**              | Partial (WP-03 Target)         | Independent CRISPR/LINCS/Perturb-seq perturbation-target disjoint validation + confounding audit  | `tests/backend/test_reasoning_engine.py`                                       |
|   8   | **CSE 2.0 (Cellular Simulation)**           | Substantial Framework (WP-04)  | Fit real kinetic time courses & profile-likelihood / multi-parameter identifiability              | `tests/backend/test_simulation_engine.py`                                      |
|   9   | **EDALE (Experimental Design)**             | Substantial Framework (WP-04)  | Chronologically masked historical experimental replay vs EIG/random/lowest-cost                   | `tests/backend/test_ai_scientist.py`                                           |
|  10   | **ABDE / BIEL Workflows A–F**               | Partial (WP-06 Target)         | Real biological input replay, retry/idempotency tests, tamper-evident human governance            | `tests/backend/test_execution_m1.py`                                           |
|  11   | **Unified BIFM**                            | Trained Prototype (`L2` prov.) | **P0-01 Fix (WP-05)**: Rebuild GatedDualSAGE strictly on training edges; zero test-graph leakage  | `tests/backend/test_bifm.py`, `tests/backend/test_phases_1_to_11.py`           |
