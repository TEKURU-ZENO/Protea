# PROTEA — Scientific Validation & Engineering Report (WP-14 → WP-23)

**Target Programme:** WP-14 through WP-23 (`L2` Provisional Research Benchmark Suite)  
**Frozen Human Split SHA-256:** `10110a45530c6951ddf165009d42156d304d09772cda529317974ae1b6e622dc` (`1,377 / 267 / 356` nodes)  
**Frozen Cross-Species Eval SHA-256:** `6d009138c6707c0912041e2690d28686e37d94d44fc316abaa9322d4d6d78bff`

---

## 1. WP-14 — Benchmark Freeze, Registry Isolation & Multi-Prefix EDALE Invariance

- **Deterministic Frozen Splits (`benchmarks/core/frozen_splits.py`)**: Materialized immutable Human family-disjoint partitions (`datasets/manifests/frozen_wp14_human_family_disjoint.json`) and shuffled Mouse/Yeast cross-species evaluation cohorts (`datasets/manifests/frozen_wp14_cross_species_eval.json`).
- **Model Version Separation (`ai/bifm/canonical_registry.py`)**: Prevented `unified_bifm_v1` / `unified_bifm_v3` / `unified_bifm_v4` metadata drift; expanded canonical registry to 12 versioned entries.
- **EDALE Multi-Prefix Future-Perturbation Invariance (`ai/experimental_design/engine.py`, `wp04_cse_edale_validation.json`)**: Verified that corrupting future historical events leaves all prefix decisions invariant across rounds `1..4` (`prefix_round_1..4 = true`).

---

## 2. WP-15 — `UnifiedBIFM` Multi-Seed Ablation & Root-Cause Failure Analysis (`wp15_ablation_tournament.json`)

Evaluated `11` MLP modality combinations and `7` `UnifiedBIFM` architecture/objective ablations across seeds `[42, 1337, 2025]` on the identical frozen WP-14 Human split:

- **Single Modalities**: `HPA Context (64d)` **`0.8269 +/- 0.0096`**, `ESM-2 (640d)` `0.8149 +/- 0.0019`, `Seq (ESM-2 + 24d)` `0.8125 +/- 0.0047`, `Domain/PTM (80d)` `0.7885 +/- 0.0129`, `Train-Only GraphSAGE (64d)` `0.6321 +/- 0.0091`.
- **Multimodal Synergy**: `Seq + Domain + Context (no graph)` **`0.8906 +/- 0.0058`** outperforming `All-4 Concat MLP` (`0.8865 +/- 0.0062`), confirming that cold-start GraphSAGE embeddings on `deg = 0` unseen test nodes degrade concatenation (`-0.0041` AUROC).
- **Root Cause of `UnifiedBIFMv3` Regression (`0.8158 +/- 0.0051`)**: Removing high-weight `tau=0.07` InfoNCE alignment (`bifm_ablate_no_infonce`) recovered **`+0.0492` AUROC (`0.8650 +/- 0.0057`, `seq_drop = 0.8024`)**; removing reconstruction recovered `+0.0248` (`0.8406`).

---

## 3. WP-16 — `PIM-1 Sequence Intelligence v2` (`wp16_pim1_v2_benchmark.json`)

Pure sequence-only 3-seed comparison on the identical frozen WP-14 Human split:

- `frozen_esm2_pairwise_mlp`: `0.7817 +/- 0.0051` (`ECE 0.0449`)
- `pim1_v1_siamese_esm2`: `0.7854 +/- 0.0105` (`ECE 0.0462`)
- `pim1_v2_bilinear_swiglu`: `0.7790 +/- 0.0073` (`ECE 0.0360`)
- `pim1_v2_residue_cross_attention`: `0.7609 +/- 0.0077` (`ECE 0.0425`)
- `pim1_v2_xgboost`: `0.7900 +/- 0.0007` (`ECE 0.0343`)
- **`pim1_v2_ensemble_temp_cal`**: **`0.8216 +/- 0.0037` AUROC (`ECE 0.0320`)** (`+0.0362` over `PIM-1 v1`).

---

## 4. WP-17 — Unwrapped Sequence Audit & MMseqs2 Cross-Species Orthology (`wp17_cross_species_orthology_audit.json`)

- **Critical Data Bug Resolution (`benchmarks/core/dataset_loader.py`)**: Discovered `processed_*_string_graph.pt` stored sequence entries as `{'ensp'/'string_id': ..., 'sequence': ...}` dicts serialized via `str(v)`, prepending dict-key text to sequences. Added `_unwrap_seq()` to restore pure amino-acid sequences across Human, Mouse, and Yeast bundles.
- **MMseqs2 (`-s 7.5 -c 0.30`) Cross-Species Stratification**:
  - **Mouse (`10090`)**: Mean max sequence identity **`56.49%`** to Human training proteins; `1,088` strict orthogroup- & homology-disjoint (`<30%` ID, zero UniProt family overlap) pairs where `unified_bifm_v3_seq_only` drops from `0.8986` (`>=70%` orthologs) to **`0.7628`** (`pim1_v2_bilinear_swiglu = 0.8336`).
  - **Yeast (`4932`)**: Mean max sequence identity **`20.16%`**; `1,711` strict remote orthogroup-disjoint pairs (`unified_bifm_v3_seq_only = 0.6568` vs `evo_conservation_blend = 0.7313` / `pim1_v1_siamese = 0.7333`; full frozen Yeast `0.7421` `pim1_v2_bilinear_swiglu`).

---

## 5. WP-18 — SAII v2 15-Complex Unbound Docking & SE(3)-Invariant EGNN (`wp18_saii_v2_structure.json`)

- Expanded from 5 to **15 Benchmark 5.5 experimental bound/unbound crystal complexes** (`10` train families / `5` strictly disjoint test families `1BVN`, `1MAH`, `1UDI`, `1EMV`, `1E6E`; `0` structural-family overlap).
- Implemented radial-basis **E(3)/SE(3)-invariant `InterfaceEGNNDockQScorer`** (`ai/structure_intelligence/equivariant_gnn.py`) verified at `se3_invariance_max_abs_diff = 0.0`.
- On held-out disjoint structural families: EGNN improves global DockQ Spearman rank correlation (`0.4683` vs physics `0.3398`) and Top-5 best DockQ (`0.6893` / hybrid `0.6978` vs physics `0.6241`), while explicit steric-clash physics remains stronger on Top-1 (`0.5943` vs hybrid `0.3757` / EGNN `0.3046`).

---

## 6. WP-19 & WP-20 — `UnifiedBIFMv4MoENet` & External Validation (`wp19_unified_bifm_v4_moe.json`, `wp20_external_validation.json`)

- **`UnifiedBIFMv4MoENet` (`ai/bifm/moe_v4.py`, 3 seeds on frozen WP-14 Human split)**:
  - **`multimodal_all_available`**: **`0.8792 +/- 0.0045`** AUROC (`seed=42: 0.8839`, 95% CI `[0.8756, 0.8943]`), `ECE = 0.0351` (`+0.0634` gain over `UnifiedBIFMv3`).
  - Learned missing-modality gate sets `rel_graph = 0.0` on unseen proteins (`non_train_deg = 0`) and `seq = 1.0` on sequence-only fallback (`0.7655 +/- 0.0042`).
  - Frozen cross-species sequence-only zero-shot: Mouse **`0.8738`** (`ECE 0.0340`), Yeast **`0.7422`** (`P@10% = 0.8817`).
- **External Physical AP-MS (`BioPlex 3.0 293T` & `BioPlex 3.0 HCT116`)**:
  - **293T (`1,796` zero-overlap physical PPIs)**: `unified_bifm_v4_multimodal` **`0.6379`** (`[0.6207, 0.6544]`), `unified_bifm_v4_seq_only` **`0.6256`** (`P@10% 0.7911`), vs `esm2_cosine` `0.5097`; `pInt >= 0.99` subset reaches **`0.6505`**; 5-fold OOF Platt recalibration reduces ECE from `0.2099` to **`0.0270`** (Isotonic `0.0181`).
  - **HCT116 (`1,550` zero-overlap physical PPIs)**: `unified_bifm_v4_multimodal` **`0.6684`** (`[0.6482, 0.6888]`, `P@10% 0.8258`), OOF Platt ECE **`0.0332`**.

---

## 7. WP-21 & WP-22 — Expanded Causal Perturbations, Production Security & Playwright E2E

- **CPIE-B Expanded SIGNOR + LINCS CMAP (`wp21_causal_edale_v2.json`)**: Merged SIGNOR chemical->protein annotations with curated targets to expand from `34` to **`106` drugs across `48` primary targets** (`97,280` raw cell-line observations -> `10,501` consensus triplets):
  - Compound-disjoint (`26` held-out drugs, `2,509` pairs): GBT **`0.8904`** AUROC (`[0.8768, 0.9012]`, `P@10% 0.9522`) vs Logistic `0.7222` / SIGNOR path `0.4984`.
  - Primary-target-disjoint (`12` held-out targets, `3,684` pairs): GBT **`0.8218`** AUROC (`[0.8087, 0.8348]`, `P@10% 0.8859`) vs Logistic `0.6506`.
  - Exposure horizon stratification: `24h` **`0.8314`** AUROC vs `6h` `0.6799`.
- **Platform Security, Persistence & Browser Verification**:
  - `extract_principal(...)` RBAC enforced uniformly across `execution.py`, `research.py`, and `agents.py` (`tests/backend/test_wp22_production_security.py`).
  - `JobManager` extended with optional PostgreSQL (`DATABASE_URL`) and Redis queue/heartbeat adapters (`services/api/biological_execution/jobs/__init__.py`) + fast connection timeouts across DB clients.
  - Headless Chromium Playwright E2E verification (`tests/e2e/test_studio_playwright.py`) passed against live FastAPI + Next.js with zero page errors.
