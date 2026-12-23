# PROTEA Final Audit & Closure Report (WP-24 through WP-30)

**Baseline Audited Commit:** `3413eee`  
**Programme:** Post-Audit Closure (`WP-24` → `WP-30`)  
**Governance Maturity Posture:** All `12` canonical models in `models/registry.json` and `models/model_cards/*.json` remain explicitly **`L2` (`PROVISIONAL_L2`, `release_approved: false`)** pending prospective wet-lab validation and authenticated dual-reviewer (`scientific_reviewer` + distinct `release_engineer`) sign-off.

---

## 1. Release Gate Summary (G1–G4)

| Release Gate                         | Description                                                                                                                                 | Status                                                                      | Verified Evidence                                                                                                                                                                                                                                                                                                     |
| :----------------------------------- | :------------------------------------------------------------------------------------------------------------------------------------------ | :-------------------------------------------------------------------------- | :-------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| **G1 — Engineering Complete**        | Unique checkpoint SHAs, populated provenance, modular execution worker & multi-tenant auth                                                  | **Closed**                                                                  | `12/12` unique checkpoint SHAs (`0` collisions in `models/registry.json`); `services/api/biological_execution/worker.py`, OIDC/JWKS + `kid` rotation + JTI revocation, owner/tenant `403` isolation, Alembic `20261223_0002`, Playwright E2E `401/200/403` + external worker                                          |
| **G2 — Scientifically Reproducible** | Frozen splits, per-example prediction exports, immutable SHA-256 manifests, clean replay                                                    | **Closed**                                                                  | `11` immutable manifests under `benchmarks/reports/manifests/` and `15` gzipped `.jsonl.gz` prediction archives under `benchmarks/reports/predictions/` verified SHA-256 bit-for-bit in `tests/backend/test_wp24_to_30_closure.py`                                                                                    |
| **G3 — Independently Validated**     | Strict remote-homology cross-species, blind vs native docking separation, double-disjoint causal/EDALE closure, untouched calibration split | **Closed (Scope Bounded)**                                                  | Mouse `10090`, Yeast `4932`, Fly `7227` (`WP-25`); controlled `UnifiedBIFM` 3-seed tournament & BioPlex split calibration (`WP-26`); 180-pose blind unbound docking vs WP-18 native ranking (`WP-27`); CPIE-B double/cell-line disjoint + `BIOMD0000000049` + `SKEMPI v1->v2` + BioPlex tissue (`WP-28`)              |
| **G4 — Production Ready**            | Real-DB distributed worker queue, crash lease recovery, auth enforcement, backup/recovery runbook                                           | **Closed for Staging/Research; External Multi-Node Infra Runtime Optional** | Verified SQLite/PostgreSQL distributed worker + lease expiry requeue (`test_wp29_distributed_worker_and_security.py`), Playwright strict auth E2E (`PROTEA_ENFORCE_AUTH=true`, `BIEL_EXTERNAL_WORKER=true`), `docs/ops/DEPLOYMENT_AND_RECOVERY_RUNBOOK.md`. Clinical `L3`/`L4` promotion intentionally remains gated. |

---

## 2. Work-Package Verified Metrics & Findings

### WP-24 — Artifact Integrity, Registry Zero-Collision & Block CIs

- Resolved the historical SHA-256 collision between `unified_bifm_v1.pt` (restored WP-05 checkpoint SHA `365827afba2fffb3...`, `metrics_full` AUROC `0.8067`) and `unified_bifm_v3.pt` (`651ab0af52138285...`, `dom_dim=80`) and fixed `training/bifm/train_unified_bifm.py` so `v3` writes exclusively to `unified_bifm_v3.pt`.
- `validate_registry_integrity()` verifies **`12` models, `12` unique checkpoint SHAs (`0` collisions)**, populated `dataset_manifest_sha256`, `split_manifest_sha256`, and `training_commit_sha`.
- Added protein/orthogroup-block bootstrap CIs (`protein_block_bootstrap_ci`, `paired_protein_block_delta`), immutable SHA-256 manifests (`benchmarks/reports/manifests/`), and per-example `.jsonl.gz` exports (`benchmarks/reports/predictions/`).

### WP-25 — Cross-Species & Remote-Homology Disjoint Evaluation (`Drosophila melanogaster` 3rd Species)

Evaluated zero-shot sequence-only transfer across `18,000` test pairs (`6,000` each for **Mouse `10090`**, **Yeast `4932`**, and newly curated **Fly `7227`** `600` proteins / `12,968` STRING edges) under both `full_species_cohort` and `strict_orthogroup_and_homology_disjoint` (`<30%` MMseqs2/BLOSUM identity + disjoint orthogroup):

| Species           | Cohort (`n`)            | `PIM-1 v1` AUROC | `PIM-1 v2` AUROC | `UnifiedBIFM v3` AUROC | `UnifiedBIFM v4` AUROC | `EvoBlend` AUROC |
| :---------------- | :---------------------- | :--------------: | :--------------: | :--------------------: | :--------------------: | :--------------: |
| **Mouse `10090`** | Full (`6,000`)          |     `0.8368`     |     `0.8386`     |        `0.8710`        |      **`0.8738`**      |     `0.8380`     |
| **Mouse `10090`** | Strict Remote (`1,088`) |   **`0.8658`**   |     `0.8336`     |        `0.7628`        |        `0.8441`        |     `0.8346`     |
| **Yeast `4932`**  | Full (`6,000`)          |     `0.7213`     |     `0.7421`     |        `0.7177`        |        `0.7422`        |   **`0.7441`**   |
| **Yeast `4932`**  | Strict Remote (`1,711`) |   **`0.7333`**   |     `0.7316`     |        `0.6568`        |        `0.7323`        |     `0.7313`     |
| **Fly `7227`**    | Full (`6,000`)          |     `0.7615`     |     `0.8997`     |        `0.9063`        |      **`0.9174`**      |     `0.8949`     |
| **Fly `7227`**    | Strict Remote (`771`)   |   **`0.8545`**   |     `0.7902`     |        `0.7594`        |        `0.7995`        |     `0.7898`     |

Key observation: `UnifiedBIFMv4` recovers `+0.0813` (Mouse), `+0.0755` (Yeast), and `+0.0401` (Fly) over `UnifiedBIFMv3` on the strict remote-homology subset, while `PIM-1 v1` remains stronger on the smallest `<30%` remote subset (`1,088`/`771` pairs). Both cohorts are reported distinctly without conflating them.

### WP-26 — UnifiedBIFM Head-to-Head Tournament & Untouched Calibration Split

Evaluated across `3` seeds (`42, 1337, 2025`, `355` protein blocks) on the exact frozen WP-14 Human split:

- `SimpleConcatMLP (Seq+Dom+Ctx)`: **`0.8946 ± 0.0071`** AUROC (`AUPRC 0.9056`, `ECE 0.0429`)
- `UnifiedBIFMv4 Evidence-Gated MoE`: **`0.8788 ± 0.0006`** AUROC (`AUPRC 0.8908`, `ECE 0.0314`; `seed=42` paired protein-block delta vs MLP `-0.0081`, `95% CI [-0.0306, +0.0148]`, `p = 0.260`)
- `V4 UniformMean Gate`: `0.8758 ± 0.0055`; `V4 NoSynergy`: `0.8719 ± 0.0042`; `V4 ForceColdGraph`: `0.8780 ± 0.0008`
- **Specialist + V4 Blend (`50/50`, `seed=42`)**: **`0.9060` AUROC (`AUPRC 0.9182`, paired protein-block delta vs TripleMLP `+0.0192`, `95% CI [+0.0084, +0.0317]`, `p = 0.0001`)**, demonstrating complementary signal when combining concatenation MLP and MoE experts.
- **Cold-start vs `30%` observed test neighborhood (`674` edges, `3,146` eval pairs)**: `deg=0` `0.5908` vs `30% observed` `0.5686`, justifying gating off inductive GraphSAGE edges at cold start.
- **Untouched BioPlex External Calibration (`1,796` 293T calibration -> `1,796` untouched 293T + `3,100` untouched HCT116)**:
  - Unadjusted 293T untouched: `AUROC 0.6184`, `ECE 0.2245` → 293T-fit Platt: **`ECE 0.0465`**, Isotonic: **`ECE 0.0253`** (`AUROC 0.6227`).
  - Unadjusted HCT116: `AUROC 0.6614`, `ECE 0.1961` → 293T-fit Platt cross-cell calibration: **`ECE 0.0343`** (`slope 1.0802`).
  - Negative sampling check (`293T`): `degree_matched_hard = 0.6359` vs `uniform = 0.6293`.

### WP-27 — Genuine Blind Unbound Docking vs Native-Pose Decoy Ranking

`benchmarks/reports/wp27_saii_blind_docking.json` strictly separates WP-18 native-superposed decoy ranking from **zero-native-coordinate blind docking** across `180` global Fibonacci-sphere + Haar `SO(3)` poses per complex (`900` total poses, `5` held-out structural families):

- `Oracle best DockQ across 180 blind samples`: `0.1086` (`lRMSD = 15.8406` Å)
- `Geom BSA`: `Top-1 = 0.0343`, `Top-5 best = 0.0545`, `Spearman = 0.0273`
- `Classical Physics`: `Top-1 = 0.0234`, `Top-5 best = 0.0599`, `Spearman = 0.0532`
- `SAII v2 EGNN`: `Top-1 = 0.0160`, `Top-5 best = 0.0504`, `Spearman = 0.0896` (highest global correlation)
- `SAII v2 Clash-Filtered Hybrid`: `Top-1 = 0.0342`, `Top-5 best = 0.0545`

Honest scope: SAII is validated as an interface decoy/pose **reranking and scoring module**; blind _ab initio_ conformational generation without >10k global candidates or generative pose refinement does not reach CAPRI Acceptable (`>= 0.23`) DockQ from 180 uniform rigid samples.

### WP-28 — Causal, Simulation, Tissue-Context & EDALE Closure

- **EDALE (`ai/experimental_design/engine.py`)**: Removed future complex-length/probe-diversity cohort filtering and cross-probe queue fallback (`strict_probe_observation_alignment = true`), replaced synthetic era text with explicit `PMID:<id>` rank proxy, and proved bitwise invariance across prefixes `round 1..4` (`wp04_cse_edale_validation.json`, `wp28_causal_edale_closure.json`).
  - Post-cutoff PMID-ordered cohort (`20` complexes): `EDALE EIG` beats `Random` on both `prequential NLL` (`0.4049` vs `0.4051`) and `EIG/cost` (`0.0412` vs `0.0365`).
  - `SKEMPI v1 -> v2_only` publication-version split (`158` v1 calibration complexes -> `20` v2-only unseen complexes): `EDALE EIG` achieves higher `EIG/cost` (`0.0750` vs `0.0675` random), while v1→v2 domain shift slightly increases NLL (`2.1573` vs `2.0615`), recorded explicitly.
- **CPIE-B LINCS Expanded**:
  - **Double-disjoint (`unseen drug AND unseen target`, `4,432` test pairs, `33` unseen drugs, `14` unseen targets)**: GBT **`0.8725`** AUROC (`95% block CI [0.7845, 0.9110]`, `AUPRC 0.8114`) vs `0.6499` LR and `0.4943` SIGNOR path.
  - **Cell-line-disjoint (held-out cell lines)**: GBT **`0.8945`** AUROC (`95% block CI [0.8662, 0.9166]`, `AUPRC 0.8249`) vs `0.7524` LR.
- **CSE Real SBML Fitting (`BIOMD0000000049`, Sasagawa 2005, `99` species, `150` reactions)**: `LSODA vs BDF` max discrepancy `1e-06`; fitting on `5%` noisy `ppERK+ppMEK` (`t <= 900s`) achieves held-out `t > 900s` RMSE `2e-06`, beating persistence (`7.4e-05`), while exposing partial parameter sloppiness on downstream readouts (`J5_k1` relative error `0.9626` vs `re2_k1` `0.2329`).
- **CAIE BioPlex Tissue Specificity (`1,127` HCT116-only vs `1,373` 293T-only)**: Normal HPA RNA `colon - kidney` co-expression does NOT separate immortalized HCT116 vs 293T exclusive AP-MS PPIs (`AUROC = 0.4947`, `p = 0.6759`), whereas `HPA single-cell` alone reaches `0.5757` on HCT116 vs degree-matched negatives and `0.5261` on 293T; `caie_context_mlp_v2` (trained on STRING `escore_experimental`) transfers weakly to zero-overlap BioPlex (`0.4944` / `0.5064`), honestly bounding its domain of validity.

### WP-29 — Distributed Worker, Multi-Tenant Auth & Authenticated E2E

- Implemented standalone worker process (`services/api/biological_execution/worker.py`) with atomic SQLite/PostgreSQL lease claiming, background heartbeats, expired-lease requeue (`reclaim_expired_leases(requeue=True)`), and `BIEL_EXTERNAL_WORKER=true` non-blocking API submission (`services/api/biological_execution/jobs/__init__.py`).
- Extended `services/api/core/security.py` with `kid` key rotation (`PROTEA_AUTH_KEYS_JSON`, `PROTEA_AUTH_ACTIVE_KID`), `jti` revocation (`revoke_token`), OIDC/JWKS `RS256` verification (`PROTEA_OIDC_JWKS_JSON` / `PROTEA_OIDC_JWKS_URL`), `tenant_id`, and `assert_resource_access` (`403` cross-owner / cross-tenant isolation across BIEL job & artifact endpoints).
- Added Alembic revision `20261223_0002_wp29_worker_ownership.py`, operations runbook (`docs/ops/DEPLOYMENT_AND_RECOVERY_RUNBOOK.md`), backend integration tests (`tests/backend/test_wp29_distributed_worker_and_security.py`), and authenticated Chromium Playwright E2E verification (`tests/e2e/test_authenticated_workflows_playwright.py`).
