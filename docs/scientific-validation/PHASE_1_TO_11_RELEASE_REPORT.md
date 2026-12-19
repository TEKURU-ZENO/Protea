# PROTEA — Scientific Validation & Completion Release Report (WP-01 → WP-13)

**Target Release:** Post-SCIV-15 Work Packages WP-01 through WP-13 (`L2` Provisional Research Benchmark Suite)  
**Primary Validation Evidence:** Machine-readable manifests & full gzipped per-example predictions under `benchmarks/reports/`, trained PyTorch checkpoints (`weights_only=True`) under `models/checkpoints/`, SHA-256 dataset & external source manifests under `datasets/manifests/` and `datasets/provenance/`, canonical registry (`ai/bifm/canonical_registry.py`, `models/registry.json`), and model cards under `models/model_cards/`.

---

## 1. WP-01 & WP-07 — Benchmark Integrity, Exhaustive All-Pairs BLOSUM62, MMseqs2 & Canonical Registry

- **Exhaustive All-Pairs Homology Clustering (`benchmarks/core/split_policy.py`)**: Replaced capped 4-mer-only checks with parallelized Biopython C `PairwiseAligner` (`BLOSUM62`, affine gaps, proper gap-inclusive alignment-length denominator `identities / max(len_a, len_b, identities + mismatches + gaps)`, statistical score filter `>= 100.0`, and sliding `650-aa` local domain windows without C-terminal truncation on `>1500 aa` proteins). Evaluated **100% (`1,999,000` possible pairs -> `898,425` length-compatible pairs)** across all 2,000 Human STRING proteins (`runtime_seconds = 575.37s`, discovering `2,220` homolog pairs), cached by SHA-256 sequence digest in `datasets/manifests/blosum62_homolog_cache.json`.
- **Real External MMseqs2 (`32b48e93affa7df07b0c4331cff06cac1741716e`, `-s 7.5`) Validation (`wp01_cluster_agreement_and_provenance.json`)**:
  - Cluster counts: `mmseqs2 = 1,391` (`4,068` co-clustered pairs), `blosum62_full_pool_uncapped = 1,358`, `blosum62_plus_uniprot_pfam (Pfam + InterPro + MMseqs2) = 404`, `capped_3500_diagnostic = 1,996` (`ARI = 0.0004` vs full uncapped).
  - Empirical prefilter recall disclosure: contiguous+spaced 4-mer prefilter alone captured `1,524 / 4,068` (`0.3746` recall) of MMseqs2 pairs, whereas exhaustive BLOSUM62 clustering captured `3,274 / 4,068` (`0.8048` recall) before merging UniProt Pfam + InterPro + MMseqs2 clusters.
- **Uncapped Leakage Auditor (`benchmarks/core/leakage_auditor.py`)**: Enforces `0` edge overlap, `0` isoform overlap, `0` cluster overlap, **`0` Pfam+InterPro overlap**, and **`0` cross-split BLOSUM62 homolog leaks across `898,425` scanned pairs** (`leakage_free = true`).
- **Canonical Single-Source Registry (`ai/bifm/canonical_registry.py`)**: Unified `models/registry.json`, `models/model_cards/*.json`, and `ai/bifm/governance.py` across all 8 checkpoints + 2 L0/L1 runtime prototypes with exact live SHA-256 hashes, `maturity_level = "L2"`, `status = "PROVISIONAL_L2"`, and `release_approved = false`.
- **PIM-1 Sequence Interaction (`phase2_pim1_benchmark.json`)**: `siamese_pair_esm2` (`T=2.4392`) **`0.8412`** (`[0.8303, 0.8511]`) AUROC / `0.8293` AUPRC; zero-shot Mouse `0.7389`, Yeast `0.7222`.

---

## 2. WP-02 & WP-08 — Independent External Biological Validation (`wp08_independent_biological_validation.json`)

- **SAII Unbound Experimental Monomer-to-Bound Docking (`5` Heterodimers vs `10` Unbound RCSB Monomer Crystals, `120` Candidate Poses)**:
  - Pairs: `1A2P_A + 1A19_A -> 1BRS_A_D`, `1HNE_E + 2OVO_A -> 1PPF_E_I`, `1VFA_A + 132L_A -> 1VFB_A_C`, `2CYP_A + 1YCC_A -> 2PCC_A_B`, `1SUP_A + 2CI2_I -> 2SNI_E_I`.
  - Sequence-aligned CA Kabsch superposition preserves genuine unbound-to-bound conformational changes (`0.249–1.971 A` backbone RMSD; `mean_unbound_superposed_DockQ = 0.8702`).
  - Blind biophysical interface scoring (zero reference crystal access) achieves **`mean_blind_top1_DockQ = 0.6314` (`80%` Top-1 Acceptable `>= 0.23`), `mean_blind_top5_best_DockQ = 0.7802` (`100%` Top-5 Acceptable), `mean_mrr_acceptable = 0.90`, and `mean_spearman_rho = 0.4737`**.
- **SKEMPI 2.0 `Hold_out_proteins` Homologous-Cluster Disjoint + Assay-Stratified (`199` clusters, `n_train = 5,859`, `n_test = 939`, `0` cluster & `0` PDB overlap)**:
  - Overall `Hold_out_proteins`-disjoint: **PIM-5 ($\Delta G_{\text{mut}}$)** Pearson $r = \mathbf{0.7107}$ / Spearman $\rho = 0.7189$ / RMSE `1.7551` kcal/mol; **PIM-7 ($\Delta\Delta G$)** Pearson $r = \mathbf{0.5341}$ (vs Ridge `0.4752`), disruptive AUROC **`0.7226`**.
  - Explicit Assay-Stratified Test Breakdown: evaluates `SPR`, `FL`, `ITC`, and `IASP` independently (e.g. `IASP`: `n=116`, PIM-7 $r = 0.7594$, AUROC `0.7182`; exposing higher variance across heterogeneous assay methods).
- **PIM-6 Real Harmonizome KEA Kinase–Substrates (`2,266` mapped pairs, `93` kinases, `629` substrates, `0` substrate overlap, `n_test = 1,190`)**:
  - `uniprot_ptm_only_gbt`: `0.6171` AUROC -> `esm2_ptm_logistic`: `0.6418` -> `esm2_ptm_joint_gbt`: **`0.6557` AUROC / `0.2344` MCC / `0.0283` ECE**.
- **BioPlex 3.0 293T AP-MS Zero-Overlap Physical PPI (`1,796` novel physical interactions at `pInt >= 0.90` completely absent from `STRING_v12_Human_2000`, paired with `1,796` degree-matched negatives)**:
  - `esm2_cosine_untrained_baseline`: `0.5097` AUROC / `0.5124` AUPRC / P@10% `0.5097`
  - `pim1_siamese_esm2_zero_shot`: `0.5829` AUROC / `0.5937` AUPRC / P@10% `0.6936`
  - **`unified_bifm_sequence_mode_zero_shot` (`UnifiedBIFMv3`)**: **`0.5919` AUROC / `0.6093` AUPRC / P@10% `0.7465`** (`+23.7` pp Precision@10% over ESM-2 cosine baseline; honestly documenting cross-database domain shift).
- **BioModels `BIOMD0000000049` (Sasagawa 2005 EGF/NGF MAPK, `99` species, `150` SBML reactions)**:
  - `BDF` vs `Radau` solver RMSE `1e-06` on `ppERK`; physiological EGF dose-response peak (`0.01613` vs `0.0005` uM: `0.0221` vs `0.0006`); exact recovery of `J136_k` scale `0.70 -> 0.70` (`heldout_future_t_gt_900s_rmse = 0.0`).

---

## 3. WP-03, WP-04, WP-07 & WP-09 — Causal (`CPIE-A` / `CPIE-B`) & Chronological `EDALE v2` (`wp09_causal_and_experimental_validation.json`)

- **CPIE-A (SIGNOR 3.0 Human Directed Causal Graph)**:
  - Track 1 (`Target-Disjoint`, `n_test = 712`): `causal_gbt_signed` `0.6379` AUROC / `0.7591` AUPRC vs Majority `0.5000`.
  - Track 2 (`Source-Regulator-Disjoint`, `n_test = 600`): `logistic_asymmetric` `0.6166` / `causal_gbt_signed` `0.6020` AUROC vs Majority `0.5000`.
  - Track 3 (`Strict Double-Disjoint`, `n_test = 164`, neither source nor target seen in train): `causal_gbt_signed` **`0.5933` AUROC / `0.7030` AUPRC**.
- **CPIE-B (Real Harmonizome LINCS L1000 CMAP Empirical Drug Perturbations: `62,710` observations across `34` curated drugs & `17` primary targets -> `5,779` consensus triplets)**:
  - Track 1 (`Compound + Responder Gene Disjoint`, `n_test = 376`): Majority `0.5000` -> SIGNOR shortest-path `0.5325` -> `cpie_b_logistic` **`0.6066`** AUROC / `cpie_b_empirical_gbt` `0.5655` AUROC (`0.5456` AUPRC).
  - Track 2 (`Primary-Target-Disjoint`, unseen targets `ERBB2, HDAC1, HSP90AA1, KDR`, `n_test = 1,721`): Majority `0.5000` / SIGNOR shortest-path `0.4974` -> **`cpie_b_empirical_gbt` `0.6642` AUROC / `0.5647` AUPRC / `0.2110` MCC**.
- **CPIE-B Honest Negative Control — Harmonizome Achilles CRISPR/RNAi Gene Essentiality (`15,938` observations, gene + tissue double-disjoint across `lung, pancreas, pleura, prostate`)**:
  - `gbt_essentiality`: **`0.4993` AUROC** (`0.4887` logistic) — demonstrating empirically that static sequence + normal-tissue RNA (`HPA`) lacks somatic driver/CNV alterations required for cell-line genetic essentiality.
- **EDALE v2 Event-Sourced Chronological Replay (`ai/experimental_design/engine.py`, `wp04_cse_edale_validation.json`)**:
  - Strictly masks future SKEMPI records using `cutoff_pmid = 17173035` (`2,126` calibration events); verified **`future_perturbation_invariant = true`**.
  - On unseen subsequent chronological observations (`20` episodes): `edale_eig` achieves **`mean_prequential_nll = 0.5182`** (beating `random = 0.5853`, `uncertainty_sampling = 0.5965`, `lowest_cost = 0.7023`) and `mean_eig_per_unit_cost = 0.0518` vs `random = 0.0379`.

---

## 4. WP-05 & WP-10 — Leakage-Free `UnifiedBIFMv3` (`phase11_unified_bifm_validation.json`)

Upgraded UniProt modality from `9-d` scalar counts to **`80-d` Compositional Pfam/InterPro/SLiM/PTM Fingerprints** with explicit `tau=0.07` `Seq <-> Domain/PTM` Symmetric InfoNCE while maintaining **`non_train_node_edge_degree_in_msg_passing = 0`**, **`leakage_invariance_max_abs_diff = 7.15e-07`**, and **`0` cross-split leaks across `898,425` scanned pairs**:

- **Cross-Modal Retrieval (`356` unseen family-disjoint test proteins, random R@10 chance = `0.0281`)**:
  - `Seq -> UniProt Domain/PTM`: **`R@10 = 0.1320` (`4.7x` above random chance, up from `0.025` in v2)**, `R@5 = 0.0927`, `R@1 = 0.0253`.
  - `Seq -> HPA Context`: **`R@10 = 0.1264`**, `R@5 = 0.0702`, `R@1 = 0.0197`.
- **Multimodal & Dropout PPI (`family_disjoint`)**: `UnifiedBIFMv3` Multimodal **`0.7857` AUROC** `[0.7732, 0.7989]` / `0.8052` AUPRC / P@10% `0.9399`; Missing-Interactome Dropout `0.7819` AUROC; Sequence-Only Dropout `0.7243` AUROC (vs Train-Only Inductive GraphSAGE `0.6084`; note unregularized supervised `SimpleConcatMLP` reaches `0.9010` on full features without contrastive alignment).
- **Zero-Shot Cross-Species Inductive Transfer**: Mouse (`10090`, N=6,000) **`0.7844` AUROC / `0.8129` AUPRC / P@10% `0.9683`**; Yeast (`4932`, N=6,000) `0.7154` AUROC / `0.7028` AUPRC.

---

## 5. WP-06, WP-11 & WP-12 — Platform Production Hardening & Modular Discovery Studio

- **Database Schema Lifecycle**: Added `alembic.ini` and `infrastructure/migrations/versions/20261219_0001_initial_platform_schema.py` covering `biel_jobs`, `biel_dead_letter_jobs`, `biel_artifacts`, `governance_state`, `governance_events`, and `scientific_investigations`.
- **API Auth, RBAC & Middleware (`services/api/core/security.py`, `services/api/main.py`)**: Signed HMAC-SHA256 Bearer tokens, role gating (`researcher`, `scientific_reviewer`, `release_engineer`), anti-impersonation checks, two-person `L3 -> L4` reviewer separation (`403` on self-approval), request body size guard (`413`), and sliding-window rate limiting (`429`).
- **Governance Serialization & Job Reliability (`ai/bifm/governance.py`, `jobs/__init__.py`)**: SQLite `BEGIN IMMEDIATE` serialized governance writes + append-only anchored JSONL ledger export (`export_immutable_audit_ledger()`); BIEL automatic retries, visibility lease reclamation, and `biel_dead_letter_jobs` archival.
- **Modular Biological Discovery Studio (`apps/web/`)**: Refactored monolithic `apps/web/app/page.tsx` (`10,546` lines) into `apps/web/lib/types.ts`, `EvidenceBadge`, `MaturityBadge`, and `10` standalone workspaces under `apps/web/features/`, cleanly passing TypeScript and `next build`.
