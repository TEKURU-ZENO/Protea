# PROTEA — Phases 1–11 Scientific Training, Benchmarking & Release Report

**Target Release:** Post-SCIV-15 Phases 1–11  
**Primary Validation Evidence:** Machine-readable manifests & per-example predictions under `benchmarks/reports/`, trained PyTorch checkpoints (`weights_only=True`) under `models/checkpoints/`, immutable SHA-256 dataset manifests under `datasets/manifests/`, and model cards under `models/model_cards/`.

---

## 1. Phase 1 — Scientific Benchmark Infrastructure v1

- Implemented modular evaluation pipeline under `benchmarks/core/`:
  - [dataset_loader.py](../../benchmarks/core/dataset_loader.py): Loads Human (`9606`, 2,000 proteins, 49,599 edges), Mouse (`10090`, 1,000 proteins, 21,790 edges), and Yeast (`4932`, 1,000 proteins, 35,448 edges) STRING graphs plus sub-evidence channels (`escore` vs `ascore` vs `dscore`), writing SHA-256 manifests to `datasets/manifests/`.
  - [split_policy.py](../../benchmarks/core/split_policy.py): Implements alignment-based sequence clustering (`aligned_sequence_identity >= 0.30`), Pfam/family grouping, isoform normalization, and protein-disjoint splitting (`dropped_cross_boundary_edges` explicitly tracked).
  - [leakage_auditor.py](../../benchmarks/core/leakage_auditor.py), [negative_sampling.py](../../benchmarks/core/negative_sampling.py), [calibration.py](../../benchmarks/core/calibration.py), [bootstrap.py](../../benchmarks/core/bootstrap.py): Zero-leakage auditing (`edge_overlap = 0`, `protein_isoform_overlap = 0`, `cluster_overlap = 0`), degree-matched hard negatives, validation-only temperature scaling, and stratified 95% bootstrap CIs.

---

## 2. Phase 2 — PIM-1 Sequence Interaction Models (`benchmarks/reports/phase2_pim1_benchmark.json`)

Evaluated on strict `sequence_cluster_disjoint` split (`1,311` train / `295` val / `394` held-out test clusters; `1,858` test edges + `1,858` degree-matched hard negatives; `24,007` cross-boundary edges dropped cleanly):

| Model                                | AUROC (95% CI)                    | AUPRC (95% CI)                    | MCC          | Brier        | ECE          |
| ------------------------------------ | --------------------------------- | --------------------------------- | ------------ | ------------ | ------------ |
| `logistic_biochem_24d`               | `0.6082`                          | `0.6311`                          | `0.1550`     | `0.2410`     | `0.0334`     |
| `logistic_esm2`                      | `0.7219`                          | `0.7262`                          | `0.3225`     | `0.2147`     | `0.0406`     |
| `random_forest_esm2`                 | `0.7272`                          | `0.7248`                          | `0.3054`     | `0.2214`     | `0.0946`     |
| `cross_attention_pair_net`           | `0.7219` (`[0.7057, 0.7386]`)     | `0.7110` (`[0.6898, 0.7302]`)     | `0.3206`     | `0.2123`     | `0.0275`     |
| **`siamese_pair_esm2` (`T=1.3724`)** | **`0.7829` (`[0.7667, 0.7979]`)** | **`0.7770` (`[0.7579, 0.7941]`)** | **`0.4126`** | **`0.1900`** | **`0.0229`** |

- **Zero-Shot Species-Disjoint Generalization (`SiamesePairESM2`)**:
  - _Mus musculus_ (`10090`, N=6,000): AUROC `0.7731` `[0.7606, 0.7838]`, AUPRC `0.7721`, Precision@10% `0.9217`, ECE `0.0642`.
  - _Saccharomyces cerevisiae_ (`4932`, N=6,000): AUROC `0.7596` `[0.7480, 0.7712]`, AUPRC `0.7168`, ECE `0.0446`.

---

## 3. Phases 3 & 4 — SAII Geometry & PIM-2..7 (`benchmarks/reports/phase3_4_pim_advanced.json`)

- **SAII 3D Coordinate Geometry (`ai/structure_intelligence/geometry.py`)**: Computes atomic contacts, H-bonds (`<= 3.5 A`), salt bridges, hydrophobic packing, steric clashes (`< 2.0 A`), BSA, $F_{\text{nat}}$, `iRMSD`, `lRMSD`, and `DockQ` (`0.8712` near-native vs `0.0452` misdocked decoy). Refuses fabricating geometry when PDB coordinates are absent (`coordinate_geometry_available=False`).
- **PIM-2 (`gbt_motif_domain` vs SLiM baselines)**: Disjoint AUROC `0.5545`, honestly showing regex motif counts alone are weaker than learned ESM representations.
- **PIM-5 (`PIM5AffinityNet` quantitative `log10(K_D/M)` on target-disjoint complexes)**: MAE `0.4365`, Spearman $\rho = 0.80$ vs Ridge baseline MAE `0.5628`, $\rho = 0.60$ (flagged small cohort pending full SKEMPI 2.0 ingestion).
- **PIM-6 (PTM motif density probe)**: Unbiased STRING AUROC `0.4850` (honestly demonstrating PhosphoSitePlus residue occupancy data is required).
- **PIM-7 (`PIM7RewiringNet` complex-disjoint $\Delta\log_{10} K_D$)**: Directional sign recovery `1.0`, MAE `0.7580`.

---

## 4. Phases 5–10 — CAIE v2, SBI, CPIE, DIT/CSE Identifiability, EDALE Replay & Workflows A–F

- **Phase 5 (`CAIE v2` on protein-disjoint STRING sub-evidence channels, N_test=369)**: `caie_context_mlp_v2` AUROC **`0.6802`** `[0.6194, 0.7263]` / AUPRC **`0.6923`** / ECE **`0.0487`** vs context-blind ablation AUROC `0.6379` / ECE `0.1133` and co-expression-only AUROC `0.5710` / ECE `0.4187`.
- **Phase 6 (`SBI` Temporal Neural State-Space on held-out MAPK perturbations)**: RMSE **`0.0416`**, $R^2 = 0.6146$ vs persistence baseline RMSE `0.1323`, $R^2 = -2.8888$.
- **Phase 7 (`CPIE`)**: Directional accuracy `1.0`, counterfactual anti-symmetry (`do(inhibit) == -do(overexpress)`) verified, effect-size MAE `0.0024`.
- **Phase 8 (`CSE 2.0` Identifiability)**: Fits kinetic rates on $t \le 15\text{s}$ and verifies local Fisher identifiability + held-out $t > 15\text{s}$ generalization (`estimate_and_audit_identifiability`).
- **Phase 9 (`EDALE` Retrospective Replay)**: Temporally masked sequential Bayesian replay beats uniform random and lowest-cost baselines on posterior probability and EIG/cost.
- **Phase 10 (BIEL Workflows A–F)**: All six workflows (`protein_to_interactome`, `structure_to_mechanism`, `mutation_to_interaction_rewiring`, `context_to_dynamic_interactome`, `perturbation_to_mechanism`, `hypothesis_to_experiment`) registered with SHA-256 artifact lineage.

---

## 5. Phase 11 — Trained `UnifiedBIFMv1` & Specialist Exit Gate (`benchmarks/reports/phase11_unified_bifm_validation.json`)

Trained jointly on `1,311` sequence-cluster-disjoint training proteins (`InfoNCE` alignment + masked-modality MSE reconstruction + `25%`-dropout PPI BCE), evaluated on `394` completely unseen test clusters (`1,858` pos / `1,858` degree-matched hard negs):

- **Full Multimodal `UnifiedBIFMv1`**: AUROC **`0.9456`** `[0.9388, 0.9524]`, AUPRC **`0.9403`** `[0.9319, 0.9486]`, MCC **`0.7307`**, Precision@10% **`0.9866`**, ECE `0.0654`.
- **Missing-Interactome Dropout (`drop_net=True`, sequence-only)**: AUROC **`0.7944`** `[0.7798, 0.8085]`, AUPRC **`0.8000`**, outperforming standalone `SiamesePairESM2` (`0.7829` AUROC / `0.7770` AUPRC).
- **Cross-Modal InfoNCE Retrieval (`394` unseen proteins)**: `Recall@1 = 0.7284`, `Recall@5 = 0.8706`, `Recall@10 = 0.9213` (vs `0.0254` random baseline).
- **Specialist Exit-Gate Decision**: Specialist `GatedDualSAGE` retains `L2` for indexed static physical links (`0.9867` transductive ROC-AUC); `UnifiedBIFMv1` earns `L2` for multimodal retrieval and missing-modality inference.
