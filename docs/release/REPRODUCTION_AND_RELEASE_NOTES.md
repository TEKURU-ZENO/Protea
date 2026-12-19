# PROTEA Research Release & Clean-Environment Reproduction Guide

**Programme:** Post-SCIV-15 Work Packages (`WP-01` → `WP-06`)  
**Maturity Scope:** Provisional `L2` Research Benchmarks (authenticated `L3`/`L4` promotion gated behind external prospective wet-lab replication)

## 1. Clean-Environment Installation

```bash
python -m pip install -r services/api/pyproject.toml
python -m pip install torch torch-geometric numpy pandas scipy scikit-learn networkx biopython pytest httpx
```

## 2. Dataset Provenance & Integrity Verification

All external datasets are recorded with upstream URLs, licenses, and SHA-256 checksums in `datasets/provenance/external_sources_manifest.json` and `datasets/manifests/*.json`:

```bash
PYTHONPATH=. python -c "import json, hashlib, glob; print(all(hashlib.sha256(open(m['source_path'],'rb').read()).hexdigest()==m['file_sha256'] for m in [json.load(open(p)) for p in glob.glob('datasets/manifests/string_v12_*.json')]))"
```

## 3. Reproducible Benchmark & Training Replay Commands

| Work Package | Replay Command                                                             | Primary Output Report                                        |
| :----------- | :------------------------------------------------------------------------- | :----------------------------------------------------------- |
| **WP-01**    | `python training/ppi/train_pim1.py`                                        | `benchmarks/reports/phase2_pim1_benchmark.json`              |
| **WP-02**    | `python training/structure/train_pim_phase3_4.py`                          | `benchmarks/reports/phase3_4_pim_advanced.json`              |
| **WP-03**    | `python training/context/train_phases_5_6_7.py`                            | `benchmarks/reports/phase5_6_7_caie_sbi_cpie.json`           |
| **WP-04**    | `python training/external_validation/run_wp04_simulation_and_discovery.py` | `benchmarks/reports/wp04_cse_edale_validation.json`          |
| **WP-05**    | `python training/bifm/train_unified_bifm.py`                               | `benchmarks/reports/phase11_unified_bifm_validation.json`    |
| **WP-06**    | `python training/external_validation/run_wp06_biel_replay.py`              | `benchmarks/reports/wp06_biel_governance_release_audit.json` |

Full per-example test predictions (untruncated) are stored as gzipped JSONL artifacts under `benchmarks/reports/predictions/`.

## 4. Verification Suite

```bash
PYTHONPATH=. pytest tests/backend/ -v
python -m black --check services/api
python -m flake8 ai benchmarks packages services training tests --count --select=E9,F63,F7,F82 --show-source --statistics
npx prettier --check "**/*.{ts,tsx,md,json}"
npm --prefix apps/web run build
```

## 5. Known Limitations & Domains of Validity

1. **Interactome Negatives**: Human/Mouse/Yeast STRING PPI benchmarks evaluate unobserved degree-matched hard negatives rather than assayed negative pairs.
2. **SAII Docking**: Measures coordinate geometry across 16 experimental crystal structures and SE(3) perturbation sensitivity; external unbound docking decoys remain out-of-scope until CAPRI/Benchmark5 ingestion.
3. **Clinical Use**: Models are strictly for computational biology research prioritization (`L2`) and not clinical diagnosis or therapeutic prescription.
