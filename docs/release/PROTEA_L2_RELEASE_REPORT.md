# PROTEA L2 Research Release Report

**Release Candidate Identifier:** `protea-v2.0.0-l2-rc1`  
**Maturity Classification:** Provisional **L2 — Scientifically Benchmarked Research Platform** (`release_approved = false` across L3/L4 diagnostic gates until independent dual-reviewer sign-off + external prospective validation)  
**Audit Programme Completed:** `WP-31` through `WP-36`

---

## 1. Executive Verdict

PROTEA (`protea-v2.0.0-l2-rc1`) is an evidence-grounded computational biology and protein interaction intelligence platform separating four distinct output epistemologies (`observed`, `curated`, `inferred`, `predicted`, and `simulated`) under canonical Pydantic v2 data contracts ([`packages/biological_contracts/contracts.py`](../../packages/biological_contracts/contracts.py)).

Across Work Packages `WP-31` through `WP-36`, the platform achieved full CI, security, statistical, provenance, evaluation, and distributed infrastructure closure:

| Work Package                                   | Scope                                                                                               | Key Verified Outcomes                                                                                                                                      |
| :--------------------------------------------- | :-------------------------------------------------------------------------------------------------- | :--------------------------------------------------------------------------------------------------------------------------------------------------------- |
| **WP-31 — CI & Security Integrity**            | Single `PyJWT[crypto]` implementation, OIDC/JWKS RS256 hardening, exception tests, Bandit cleanup   | Zero `bandit` High/Medium/Low findings; `npm audit` zero high vulnerabilities; explicit `HTTPException` auth/OIDC unit & RBAC checks passing.              |
| **WP-32 — Statistical & Artifact Integrity**   | Multiplicity-preserving dyadic cluster bootstrap, write-once manifests, deterministic gzip archives | Verified hub-cluster multiplicity preservation (`w = counts[a] * counts[b]`), `mtime=0` deterministic archives, 13 valid manifests, `wp15..wp28` archives. |
| **WP-33 — Model Lineage & Provenance**         | Runtime `TrainingRunTracker`, machine-readable DAG (`lineage_graph.json`), honest classification    | 12/12 registered checkpoints SHA-verified (`0` collisions, `0` unverified), `119` lineage edges; legacy reports tagged `metrics_only_historical_result`.   |
| **WP-34 — Scientific Evaluation Closure**      | Unfiltered SKEMPI `v1->v2` EDALE, CSE trajectory provenance, orthogroup CI, 3-seed Human tournament | `val_tuned_specialist_stack` reaches `0.9093 +/- 0.0001` AUROC (`ECE 0.0276`); Holm-Bonferroni corrected cluster deltas verified across 3 seeds.           |
| **WP-35 — Distributed Runtime Validation**     | Live PostgreSQL 16 `FOR UPDATE SKIP LOCKED`, Redis queue, worker crash/DLQ, S3 object store         | Concurrent multi-worker claiming, lease expiration reclaim recovery, DLQ dead-lettering, `/metrics` Prometheus gauges, fail-fast S3 mode verified live.    |
| **WP-36 — Independent L2 Release Preparation** | Frozen `protea-v2.0.0-l2-rc1` artifacts, release report, model/dataset cards, limitations, runbook  | Independent documentation across architecture, limitations, reproducibility, security/operations, model cards, and dataset cards.                          |

---

## 2. Headline Verified Benchmark Summary (`WP-34`)

All numbers below come directly from [`benchmarks/reports/wp34_scientific_closure.json`](../../benchmarks/reports/wp34_scientific_closure.json) on the frozen WP-14 Human split (`1,377` train / `267` val / `356` test proteins; `4,494` degree-matched hard test pairs) across `SEEDS = [42, 1337, 2025]`:

| Model / Ensemble                                       | Human AUROC (3-Seed Mean +/- Std) | Human AUPRC  | Human Brier  |  Human ECE   | Paired `delta_auroc` vs `SimpleConcatMLP` (Holm-Bonferroni `p`) |
| :----------------------------------------------------- | :-------------------------------: | :----------: | :----------: | :----------: | :-------------------------------------------------------------: |
| **`val_tuned_specialist_stack`** (fit strictly on val) |      **`0.9093 +/- 0.0001`**      | **`0.9226`** | **`0.1199`** | **`0.0276`** |                  `+0.0191` (`p_holm = 0.0198`)                  |
| **`blend_50_50_triple_v4`** (un-tuned 50/50 blend)     |        `0.9079 +/- 0.0010`        |   `0.9209`   |   `0.1252`   |   `0.0598`   |                  `+0.0193` (`p_holm = 0.0198`)                  |
| **`simple_concat_mlp`** (`Seq+Dom+Ctx`)                |        `0.8906 +/- 0.0012`        |   `0.9087`   |   `0.1339`   |   `0.0393`   |                            Reference                            |
| **`unified_bifm_v4_moe`** (evidence-gated MoE)         |        `0.8747 +/- 0.0056`        |   `0.8871`   |   `0.1445`   |   `0.0290`   |                                —                                |
| **`pim1_v2_swiglu`** (pure sequence specialist)        |             `0.7715`              |   `0.7535`   |   `0.1946`   |   `0.0305`   |                                —                                |

Cross-species zero-shot sequence-only evaluation (`WP-34.3`, `6,000` sampled pairs per full species cohort; strict orthogroup- and `<30%` MMseqs2-homology-disjoint subsets):

- **Mouse (`10090`)**: Full (`991` proteins, `698` orthogroups): `unified_bifm_v4_seq_only` **`0.8738` AUROC (`ECE 0.0340`)**. Strict remote-disjoint (`1,088` pairs, `358` proteins, `309` orthogroups): `v4_seq_only` **`0.8441`** (orthogroup 95% CI `[0.7917, 0.8889]`), `pim1_v1_siamese` **`0.8658`** (higher AUROC, weaker calibration `ECE 0.1575`).
- **Yeast (`4932`)**: Full (`972` proteins, `943` orthogroups): `v4_seq_only` **`0.7422`** vs `v3_seq_only` `0.7177`. Strict remote-disjoint (`1,711` pairs, `564` proteins, `560` orthogroups): `v4_seq_only` **`0.7323`** (orthogroup 95% CI `[0.6777, 0.7794]`), `pim1_v1_siamese` `0.7333`, `pim1_v2` `0.7316` (`ECE 0.0299`).
- **Fly (`7227`)**: Full (`599` proteins, `567` orthogroups): `v4_seq_only` **`0.9174` AUROC (`ECE 0.0345`)**. Strict remote-disjoint (`771` pairs, `236` proteins, `229` orthogroups): `v4_seq_only` **`0.7995`** vs `pim1_v1_siamese` **`0.8545`**.

---

## 3. Release Readiness Boundaries

- **Approved Scope (`L2`):** Computational biological candidate prioritization, context-conditioned hypothesis generation, deterministic ODE pathway exploration, and reproducible offline benchmarking.
- **Not Approved (`L3`/`L4`):** Clinical diagnostics, therapeutic dose selection, prospective wet-lab trial decision automation without human experimental verification, or standalone blind protein-protein docking selection.
