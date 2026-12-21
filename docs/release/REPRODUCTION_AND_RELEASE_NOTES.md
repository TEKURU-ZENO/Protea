# PROTEA Research Release & Clean-Environment Reproduction Guide

**Programme:** Post-SCIV-15 Completion & Independent Validation Programme (`WP-01` → `WP-23`)  
**Maturity Scope:** Provisional `L2` Research Benchmarks (authenticated dual-reviewer `L3`/`L4` promotion gated via `scientific_reviewer` + distinct `release_engineer`)

## 1. Clean-Environment Installation & Database Migration

```bash
python -m pip install -r services/api/pyproject.toml
python -m pip install torch torch-geometric numpy pandas scipy scikit-learn networkx biopython pytest httpx
python -m alembic upgrade head
```

## 2. Dataset Provenance & Integrity Verification

All external datasets are recorded with upstream URLs, licenses, and SHA-256 checksums in `datasets/provenance/external_sources_manifest.json` and `datasets/manifests/*.json`:

```bash
PYTHONPATH=. python -c "import json, hashlib, glob; print(all(hashlib.sha256(open(m['source_path'],'rb').read()).hexdigest()==m['file_sha256'] for m in [json.load(open(p)) for p in glob.glob('datasets/manifests/string_v12_*.json')]))"
```

## 3. Reproducible Benchmark & Validation Replay Commands

| Work Package  | Replay Command                                                             | Primary Output Report                                             |
| :------------ | :------------------------------------------------------------------------- | :---------------------------------------------------------------- |
| **WP-01/07**  | `python training/ppi/train_pim1.py`                                        | `benchmarks/reports/phase2_pim1_benchmark.json`                   |
| **WP-02**     | `python training/structure/train_pim_phase3_4.py`                          | `benchmarks/reports/phase3_4_pim_advanced.json`                   |
| **WP-03**     | `python training/context/train_phases_5_6_7.py`                            | `benchmarks/reports/phase5_6_7_caie_sbi_cpie.json`                |
| **WP-04/07**  | `python training/external_validation/run_wp04_simulation_and_discovery.py` | `benchmarks/reports/wp04_cse_edale_validation.json`               |
| **WP-05/10**  | `python training/bifm/train_unified_bifm.py`                               | `benchmarks/reports/phase11_unified_bifm_validation.json`         |
| **WP-06**     | `python training/external_validation/run_wp06_biel_replay.py`              | `benchmarks/reports/wp06_biel_governance_release_audit.json`      |
| **WP-08**     | `python training/external_validation/run_wp08_independent_benchmarks.py`   | `benchmarks/reports/wp08_independent_biological_validation.json`  |
| **WP-09**     | `python training/external_validation/run_wp09_causal_and_experimental.py`  | `benchmarks/reports/wp09_causal_and_experimental_validation.json` |
| **WP-14**     | `python benchmarks/core/frozen_splits.py`                                  | `datasets/manifests/frozen_wp14_*.json`                           |
| **WP-15**     | `python training/bifm/run_wp15_ablation_tournament.py`                     | `benchmarks/reports/wp15_ablation_tournament.json`                |
| **WP-16**     | `python training/ppi/train_pim1_v2.py`                                     | `benchmarks/reports/wp16_pim1_v2_benchmark.json`                  |
| **WP-17**     | `python training/external_validation/run_wp17_cross_species_audit.py`      | `benchmarks/reports/wp17_cross_species_orthology_audit.json`      |
| **WP-18**     | `python training/structure/run_wp18_saii_v2.py`                            | `benchmarks/reports/wp18_saii_v2_structure.json`                  |
| **WP-19**     | `python training/bifm/train_unified_bifm_v4.py`                            | `benchmarks/reports/wp19_unified_bifm_v4_moe.json`                |
| **WP-20**     | `python training/external_validation/run_wp20_external_validation.py`      | `benchmarks/reports/wp20_external_validation.json`                |
| **WP-21**     | `python training/external_validation/run_wp21_causal_and_edale_v2.py`      | `benchmarks/reports/wp21_causal_edale_v2.json`                    |
| **WP-22 E2E** | `python tests/e2e/test_studio_playwright.py`                               | Headless Chromium UI + Live FastAPI verification                  |
| **Registry**  | `python ai/bifm/canonical_registry.py`                                     | `models/registry.json` & `models/model_cards/*.json`              |

Full per-example test predictions (untruncated) are stored as gzipped JSONL artifacts under `benchmarks/reports/predictions/`.

## 4. Production Auth & Middleware Configuration

- `PROTEA_AUTH_SECRET`: >=24-character HMAC-SHA256 signing secret (required when `ENVIRONMENT=production`).
- `PROTEA_ENFORCE_AUTH=true`: Enforces `Authorization: Bearer <token>` on governance & BIEL job execution routes.
- `PROTEA_MAX_BODY_BYTES`: Request payload ceiling (default `2097152`, returning `413`).
- `PROTEA_RATE_LIMIT_PER_MIN`: Optional per-IP sliding-window limit on `/api/v1/` (returning `429`).

## 5. Verification Suite

```bash
PYTHONPATH=. python -m pytest tests/backend/ -v
python -m black --check services/api
python -m flake8 ai benchmarks packages services training tests --count --select=E9,F63,F7,F82 --show-source --statistics
npx prettier --check "**/*.{ts,tsx,md,json}"
npm --prefix apps/web run build
```

## 6. Known Limitations & Domains of Validity

1. **Cross-Database Domain Shift (`BioPlex` vs `STRING`)**: Zero-shot AUROC on `1,796` novel BioPlex 3.0 293T physical AP-MS interactions is `0.5829` (`Siamese ESM-2`) and `0.5919` (`UnifiedBIFMv3`) compared against `0.8412` within STRING v12.
2. **Gene Essentiality Negative Control (`Achilles`)**: Static ESM-2 + normal-tissue HPA RNA scores `0.4993` AUROC on unseen gene+tissue Achilles CRISPR essentiality, reflecting absence of somatic oncogenic mutation/CNV inputs.
3. **Prefilter vs Exhaustive Alignment**: Fast contiguous/spaced 4-mer seeding alone captures `0.3746` of MMseqs2 `-s 7.5` pairs; therefore Human benchmarks use the exhaustive `1,999,000`-pair BLOSUM62 cache (`0.8048` pair recall vs MMseqs2) merged with MMseqs2 + UniProt Pfam + InterPro.
4. **Multimodal Regularization Tradeoff**: Joint contrastive + reconstruction regularization in `UnifiedBIFMv3` enables cross-modal retrieval (`Domain/PTM R@10 = 0.1320`) and zero-shot Mouse transfer (`0.7844` AUROC) with lower full-modality PPI AUROC (`0.7857`) than an unregularized `SimpleConcatMLP` (`0.9010`).
5. **Research Scope**: All models remain `L2` computational research tools, not clinical diagnostics.
