# PROTEA Scientific Limitations & Negative Controls Register

**Release Scope:** `protea-v2.0.0-l2-rc1` (`L2` Provisional Research Platform)

This document records empirical failures, negative controls, domain-shift drops, identifiability limits, and protocol distinctions observed across `WP-08` through `WP-34`. No limitation is hidden or averaged out.

---

## 1. Cross-Database Domain Shift & Probability Miscalibration (`BioPlex 3.0`)

- **Observation (`WP-20` / `WP-26`):** Zero-shot prediction of physical AP-MS interactions in **BioPlex 3.0 293T** (`1,796` novel positives absent from STRING training edges) drops from `0.87–0.91` internal STRING AUROC to **`0.6379`** (`unified_bifm_v4_multimodal`), **`0.6256`** (`unified_bifm_v4_seq_only`), **`0.5984`** (`pim1_v2_bilinear_swiglu`), and **`0.5829`** (`pim1_v1_siamese`). Zero-shot uncalibrated ECE on BioPlex reaches `0.18–0.21` (`unified_bifm_v4_seq_only` ECE `0.1975`).
- **Implication:** Decision thresholds tuned on STRING functional/physical subscores do **not** transfer calibrated probabilities to affinity purification mass spectrometry (AP-MS) physical interactomes without target-assay recalibration (e.g., Platt scaling fit on held-out calibration split).

---

## 2. Genuine Blind Rigid-Body Docking vs Native-Pose Decoy Ranking (`WP-27` vs `WP-18`)

- **WP-18 (Decoy Ranking):** When sampling local perturbations and wide SO(3) decoys around superposed unbound chains (`140` poses across 5 held-out structural families), `InterfaceEGNNDockQScorer` achieves `0.4683` mean Spearman rank correlation with DockQ and `0.6893` Top-5 DockQ, while Top-1 EGNN (`0.3046`) still trails classical steric-clash physics energy (`0.5943`).
- **WP-27 (Genuine Blind Docking, Zero Bound Coordinates):** When unbound chains are independently centered at the origin and rotated/translated globally (`180` poses per complex via 36 Fibonacci directions), oracle best pose within the 180-pose budget reaches only `0.1086` mean DockQ; `saii_v2_egnn` Top-1 is **`0.0160`** DockQ and clash-filtered hybrid Top-1 is **`0.0342`** (`Top-5: 0.0545`).
- **Implication:** `saii_v2_egnn` is validated strictly for **post-docking decoy ranking / rescoring** of candidate poses; it must **never** be described as a competitive de novo blind global docking solver.

---

## 3. Cellular Simulation Parameter Recovery (`BIOMD49` Sasagawa 2005) (`WP-34.2`)

- **Trajectory Provenance:** Both **BIOMD10** (`Kholodenko 2000`) and **BIOMD49** (`Sasagawa 2005`, `99` species, `150` SBML reactions) are tagged strictly as `simulated_from_published_sbml`. No noisy wet-lab experimental phospho-proteomics timecourse was available for this suite.
- **Weak Fisher Identifiability on `BIOMD49`:** Using only `ppERK` and `ppMEK` under `5%` multiplicative observation noise on `t <= 900s`, local finite-difference Fisher Information (`min_eigenvalue = 0.0110`) yields `estimated_multipliers = {re2_k1: 0.9247, J5_k1: 0.0486}` against planted `(0.75, 1.30)` with large standard error `se_re2_k1 = 9.5405`. Because trajectories settle near steady state for `t > 900s`, unfitted nominal literature SBML parameters achieve `0.0000` clean steady-state RMSE vs `2e-6` fitted (`beats_nominal_sbml_and_persistence = false`).
- **Implication:** Kinetic parameter estimation requires informative dynamic readouts covering transient excitation regimes and Fisher identifiability screening before accepting recovered rate constants.

---

## 4. Retrospective SKEMPI `v1 -> v2` EDALE Replay (`WP-34.1`)

- **Protocol Scope:** Tagged `retrospective_historical_replay = true`. Assay likelihoods calibrated on `SKEMPI_v1` are replayed sequentially against `SKEMPI_v2`-only complexes using mutation localization tiers (`CORE_ASSAY` cost `1.6`, `RIM_ASSAY` `1.3`, `PERIPHERAL_ASSAY` `1.0`) as proxy experiments.
- **Observed Result on Unfiltered `all_v2_unseen_complexes` (budget `k = 4`):** `edale_eig` achieves **`1.2780`** mean prequential NLL (`0.0417` EIG/cost), outperforming `random` (`1.3709`, `0.0311`), `uncertainty_sampling` (`1.4421`, `0.0248`), and `historical_empirical_heuristic` (`1.4450`, `0.0268`), while matching `lowest_cost` (`1.2736`, `0.0415`) because cheap `PERIPHERAL_ASSAY` queries accumulate more evidence under fixed budgets.
- **Implication:** Demonstrates Bayesian experimental prioritization under curated retrospective labels, not prospective closed-loop laboratory execution.

---

## 5. Cold-Start Graph Convolution & Single-Modality Specialists (`WP-26` / `WP-34.3`)

- **Zero Graph Signal on Cold-Start Nodes:** When a queried protein has `degree = 0` in training edges, `UnifiedBIFMv4MoENet` gates the relational graph expert weight to `0.0` (`coldstart_deg0` inductive behavior). Graph message passing only improves link prediction when target nodes already have partial observed neighbors in training space (`WP-26` 30% observed neighborhood ablation).
- **Strict Orthogroup Generalization Gap:** On strict remote-homology subsets (`<30%` MMseqs2 identity + zero shared symbol + zero shared UniProt family), sequence-only `pim1_v1_siamese` (`0.8658` Mouse, `0.8545` Fly) outperforms `unified_bifm_v4_seq_only` (`0.8441` Mouse, `0.7995` Fly) on raw ranking, whereas `unified_bifm_v4` delivers substantially lower probability calibration error (`ECE 0.0839` Mouse, `0.0727` Fly vs `0.1575`, `0.1058`).
- **Pre-WP-33 Checkpoints & Pre-WP-15 Reports:** The 12 checkpoints saved prior to WP-33 runtime tracking carry provenance class `reproducible_with_limitations` (provenance reconstructed retrospectively via tracked scripts, git commit log, and checkpoint weights); legacy `phase2..wp09` JSON reports lack `protea.prediction_archive.v1` strict row IDs and are classified `metrics_only_historical_result`.
- **Negative Control (`WP-20` Achilles Essentiality):** Static ESM-2 + normal-tissue HPA RNA expressions score chance (`~0.50` AUROC) on held-out cancer cell-line gene essentiality (`CRISPR Achilles`), confirming that genomic alteration context (somatic mutations, CNVs) cannot be proxied from baseline germline expression alone.
