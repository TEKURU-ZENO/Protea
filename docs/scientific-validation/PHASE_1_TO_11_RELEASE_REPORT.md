# PROTEA — Phases 1–11 Scientific Validation & Completion Release Report (WP-01 → WP-06)

**Target Release:** Post-SCIV-15 Work Packages WP-01 through WP-06  
**Primary Validation Evidence:** Machine-readable manifests & full gzipped per-example predictions under `benchmarks/reports/`, trained PyTorch checkpoints (`weights_only=True`) under `models/checkpoints/`, SHA-256 dataset & external source manifests under `datasets/manifests/` and `datasets/provenance/`, validation protocols under `validation/protocols/`, and model cards under `models/model_cards/`.

---

## 1. WP-01 — Benchmark Integrity, Full-Pool BLOSUM62 Clustering & Provenance

- **Full-Pool Uncapped Homology Clustering ([split_policy.py](../../benchmarks/core/split_policy.py))**: Replaced `SequenceMatcher` + 3,500-check cap with Biopython C `PairwiseAligner` (`BLOSUM62`, affine gaps) parallelized across 14 CPU workers over **100% (`459,850` pairs)** of the 4-mer + spaced 4-mer candidate pool (`205,453` length-compatible pairs aligned in `310.8s`, discovering `1,462` homolog pairs).
- **Cluster Agreement Discovery (`wp01_cluster_agreement_and_provenance.json`)**: Removing the 3,500-pair cap collapsed the 2,000 Human STRING proteins from `1,996` naive clusters to **`1,485`** BLOSUM62 clusters and **`820`** combined BLOSUM62 + reviewed UniProtKB Pfam clusters (`ARI = 0.0057` vs the capped heuristic).
- **Remote-Homology & Pfam Leakage Audit (`leakage_auditor.py`)**: Enforces `0` edge overlap, `0` isoform overlap, `0` cluster overlap, **`0` UniProt Pfam overlap**, and `0` cross-split BLOSUM62 pairs `>= 0.30` identity (`max_observed_cross_split_blosum62_identity = 0.2778` across `1,200` scanned cross-split pairs).
- **PIM-1 Sequence Interaction (`phase2_pim1_benchmark.json`)** on strict `family_disjoint` split (`1,300` train / `300` val / `400` test nodes; `2,579` positive + `2,579` degree-matched hard negatives):
  - `logistic_biochem_24d`: `0.6704` AUROC / `0.6750` AUPRC
  - `logistic_esm2`: `0.8128` AUROC / `0.8269` AUPRC
  - `random_forest_esm2`: `0.8298` AUROC / `0.8455` AUPRC
  - `cross_attention_pair_net`: `0.8000` AUROC (`[0.7882, 0.8109]`)
  - **`siamese_pair_esm2` (`T=2.4392`)**: **`0.8412`** (`[0.8303, 0.8511]`) AUROC / `0.8293` AUPRC / `0.5221` MCC
  - Zero-shot cross-species: _Mus musculus_ (`10090`, N=6,000) `0.7389` AUROC; _Saccharomyces cerevisiae_ (`4932`, N=6,000) `0.7222` AUROC.

---

## 2. WP-02 — SAII & PIM-2..7 Real External Benchmarks (`phase3_4_pim_advanced.json`)

All synthetic toy scripts removed and replaced by verified external cohorts (`datasets/provenance/external_sources_manifest.json`):

- **PIM-2 (UniProt Reviewed Pfam + InterPro + SLiMs, 95.7% mapped, `family_disjoint`)**: Motif-only GBT `0.6288` AUROC vs Domain-only GBT **`0.6540`** AUROC (`0.6661` AUPRC) vs Joint Motif+Domain GBT `0.6523` AUROC (`0.7907` Precision@10%).
- **SAII / PIM-3 (`16` Experimental RCSB PDB Crystal Complexes)**: Direct 3D coordinate geometry across 16 PDBs (`mean_residue_contacts = 67.69`, `mean_bsa_estimate_A2 = 2900.62 A^2`), discriminating SE(3) near-native (`mean DockQ = 0.9597`) vs rigid-body shifted poses (`mean DockQ = 0.0512`).
- **PIM-4 (EBI Complex Portal `9606`, `2,533` complexes / `823` mapped multimers, `0` shared subunits)**: `trained_stoichiometry_complex_lr` AUROC `0.9732` / AUPRC `0.9813` / log-loss `0.1144` (halving calibration log-loss vs `0.2826` pairwise PPI mean).
- **PIM-5 & PIM-7 (SKEMPI 2.0: `7,085` rows $\to$ `6,798` valid across `341` `#Pdb`-disjoint complexes; `4,850` train / `846` val / `1,102` test)**:
  - **PIM-5 ($\Delta G_{\text{mut}}$, kcal/mol)**: `pim5_affinity_net` MAE **`1.3331`** (vs Ridge `1.3548`), Spearman $\rho = 0.8556$; **WT-free 16-PDB 3D Structural Cohort (`1,106` train / `422` held-out test)**: `gbt_3d_interface_no_wt` Pearson **$r = 0.6719$**, Spearman **$\rho = 0.6238$**, MAE `1.7888` kcal/mol without any WT affinity input.
  - **PIM-7 ($\Delta\Delta G_{\text{exp}}$, kcal/mol)**: `pim7_rewiring_net` MAE **`1.2536`** (vs `1.3274` Ridge / `1.4012` mean baseline), Pearson $r = 0.4715$, Spearman $\rho = 0.4565$, sign recovery `0.8022`, disruptive ($\Delta\Delta G \ge 1.0$) AUROC `0.7119`; **`AB/AG` antibody-antigen family holdout (`1,131` mutations)**: AUROC **`0.7830`**, Precision@10% `0.8938`.
- **PIM-6 (UniProt Site-Level PTM Cohorts on `1,438` modified proteins)**: Phosphorylation `0.5807` AUROC, Acetylation `0.5596`, Combined `0.6026` (`Precision@10% = 0.7946`), Ubiquitination `0.5000` (honest negative baseline reflecting `MOD_RES` vs `CROSSLNK` annotation separation).

---

## 3. WP-03 — CAIE v2, SBI & CPIE Real Biological Cohorts (`phase5_6_7_caie_sbi_cpie.json`)

- **Phase 5 — CAIE v2 (Protein-disjoint + `16` strictly held-out HPA Tissues & Single-Cell Types)**: `caie_context_mlp_v2` AUROC **`0.6550`** `[0.5911, 0.7054]` / AUPRC `0.6454` / ECE `0.0755` vs context-blind `0.5885` and HPA co-expression baseline `0.5159` (`ECE 0.3818`).
- **Phase 6 — SBI**:
  - **BioModels `BIOMD0000000010` (Kholodenko 2000) MAPK Dynamics**: Neural state-space Spearman $\rho = 0.8814$, $R^2 = 0.6875$ vs VAR-1 linear baseline ($\rho = 0.8311$, $R^2 = 0.8790$) and persistence ($R^2 = -1.4940$).
  - **HPA Single-Cell (`306,250` rows) vs SIGNOR Physical (`N=1,600`)**: AUROC `0.5541`, empirically separating single-cell transcript co-expression from physical causal signaling.
- **Phase 7 — CPIE (SIGNOR 3.0 Human Causal Network: `2,032` train / `760` test across `164` held-out targets)**: `causal_gbt_signed` AUROC **`0.6685`** `[0.6315, 0.7085]` / AUPRC **`0.7788`** / Precision@10% **`0.9211`** (vs majority `0.5000` and asymmetric logistic `0.6220`); preserved on direct-only confounding subset (`N=676`, AUROC `0.6682`, Precision@10% `0.9265`).

---

## 4. WP-04 — CSE Multi-Parameter Identifiability & EDALE Discovery Replay (`wp04_cse_edale_validation.json`)

- **CSE (`BioModels BIOMD0000000010`)**: Solver agreement (`LSODA` vs `Radau` max abs diff `0.000586`); multi-parameter `(V1, k7)` recovery from $t \le 600\text{s}$ to held-out $t > 600\text{s}$ under `0%`, `3%`, and `8%` noise (`0.0001`, `0.0118`, and `0.0265` mean relative parameter error); strictly U-shaped profile likelihoods + 2D Fisher eigenvalues `(14896.7, 1549467.5)` (`cond = 104.01`, `jointly_identifiable = true`).
- **EDALE Chronological SKEMPI 2.0 / SIGNOR Discovery Replay (`16` complexes)**: `edale_eig` achieves `0.8153 bits` cumulative information gain and `0.0948` EIG per unit cost (beating random `0.0889`, uncertainty sampling `0.0841`, and lowest-cost `0.0821`; `43.75%` vs `18.75%` lowest-cost discovery rate).

---

## 5. WP-05 — Leakage-Free `UnifiedBIFMv2` (`phase11_unified_bifm_validation.json`)

Eliminated the P0-01 full-graph `Z_norm` leakage: fresh `GraphSageLinkPredictor` trained strictly on `(train_nodes=1300, train_edges=20603)` ONLY under the WP-01 `family_disjoint` split (**`non_train_node_edge_degree_in_msg_passing = 0`**, **`leakage_invariance_max_abs_diff = 9.54e-07`**, **`zero_test_graph_leakage_verified = true`**). Integrated 4 real modalities (`ESM-2+biochem 664d`, `train-only graph 64d`, `UniProt Pfam/PTM 9d`, `HPA tissue/subcell/single-cell 64d`):

- **`UnifiedBIFMv2` Full Multimodal**: AUROC **`0.8067`** `[0.7959, 0.8177]`, AUPRC **`0.8265`**, Precision@10% **`0.9690`**, ECE `0.0690` (vs `train_only_inductive_gated_dual_sage` `0.7034` and `hpa_context_only_mlp` `0.7070`).
- **Missing-Interactome Dropout (`drop_net=True`)**: AUROC **`0.8036`**, AUPRC **`0.8218`**; **Sequence-Only Dropout**: AUROC **`0.7858`**.
- **Unseen Cross-Modal Retrieval (`400` unseen proteins)**: `Seq -> HPA Context Recall@10 = 0.1700` (**6.8x** random `0.0250`).
- **Zero-Shot Cross-Species Inductive Transfer**: Mouse (`10090`, N=6,000) AUROC **`0.7729`** / Precision@10% **`0.9500`** (exceeding specialist Phase 2 Siamese `0.7389`); Yeast (`4932`, N=6,000) AUROC `0.7140`.

---

## 6. WP-06 — BIEL Real-Input Replay, Tamper-Evident Governance & Release (`wp06_biel_governance_release_audit.json`)

- **All 6 BIEL Workflows (A–F)** replayed cleanly with genuine biological inputs (`HRAS`, experimental crystal `4G0N.pdb.gz`, `BRAF V600E`, `Lung/Osimertinib`, `EGFR` inhibition, human-gated EDALE assay ranking).
- **Tamper-Evident Governance Ledger**: Cryptographically hash-chained SQLite audit log (`prev_event_hash` $\to$ `event_sha256` with `verify_audit_chain()`), authenticated reviewer validation (rejecting anonymous/placeholder strings), and strict L2 vs L3/L4 release-approval separation.
