# PROTEA Reproducibility Manifest (`protea-v2.0.0-l2-rc1`)

**Release Tag:** `protea-v2.0.0-l2-rc1`  
**Contract Source:** [`packages/biological_contracts/__init__.py`](../../packages/biological_contracts/__init__.py)  
**Lineage Graph:** [`models/provenance/lineage_graph.json`](../../models/provenance/lineage_graph.json)

---

## 1. Environment & Dependency Reproduction

- **Python Runtime:** Python `>=3.11` (verified on Python `3.14.3` Windows & Linux CI), dependencies pinned in [`services/api/pyproject.toml`](../../services/api/pyproject.toml) (`PyJWT[crypto]>=2.8.0,<3.0.0`, `cryptography>=42.0.0`, `httpx>=0.27.0`, `torch`, `torch_geometric`, `scikit-learn`, `scipy`, `sqlalchemy`, `psycopg2`, `redis`, `boto3`, `prometheus-client`).
- **Frontend Runtime:** Node.js `20` + Next.js (`apps/web/package.json`, root `package-lock.json`).
- **Homology Search Tooling:** MMseqs2 (`easy-search -s 7.5`) invoked via WSL2/Linux in cross-species audits (`WP-17`, `WP-25`, `WP-34`).

---

## 2. Frozen Dataset & Split Manifests (`SHA-256` Verified)

| Artifact Path                                               | ID / Description                              | Verified SHA-256 (Prefix / Full)                                   |
| :---------------------------------------------------------- | :-------------------------------------------- | :----------------------------------------------------------------- |
| `datasets/manifests/string_v12_human_2000_manifest.json`    | `STRING_v12_Human_2000` (2,000 proteins)      | `278178b5abc69dc621cb083a16e0df9bc796d7679001c32740332f0649bec281` |
| `datasets/manifests/string_v12_mouse_1000_manifest.json`    | `STRING_v12_Mouse_1000` (TaxID `10090`)       | `d9f8bede9d2de881...`                                              |
| `datasets/manifests/string_v12_yeast_1000_manifest.json`    | `STRING_v12_Yeast_1000` (TaxID `4932`)        | `bccb764a079947ba...`                                              |
| `datasets/manifests/frozen_wp14_human_family_disjoint.json` | `WP-14` Human family-disjoint split           | `10110a45530c6951ddf165009d42156d304d09772cda529317974ae1b6e622dc` |
| `datasets/manifests/frozen_wp14_cross_species_eval.json`    | `WP-14` frozen Mouse & Yeast evaluation pairs | `6d009138c6707c09...`                                              |
| `datasets/provenance/external_sources_manifest.json`        | SKEMPI 2.0, BioModels, RCSB PDB, BioPlex, KEA | Checked via `validate_model_and_benchmark_lineage()`               |

---

## 3. Immutable Benchmark Reports, Prediction Archives & Manifests (`WP-32..34`)

All `wp15..wp28` and `wp34` manifests live in `benchmarks/reports/manifests/` and bind their report JSON SHA-256, deterministic `mtime=0` prediction archive (`.jsonl.gz`), split manifest SHA-256, and model checkpoint SHA-256s:

```powershell
$env:PYTHONPATH="."; python -c "
from benchmarks.core.manifest_registry import verify_all_manifests
from benchmarks.core.provenance_validator import validate_model_and_benchmark_lineage
manifests = verify_all_manifests()
lineage = validate_model_and_benchmark_lineage(require_no_unverified_models=True)
print('Valid manifests:', len(manifests), 'Lineage edges:', lineage['edge_count'])
"
```

Key WP-32..WP-34 reproduction scripts:

- `python benchmarks/core/export_wp17_18_predictions.py` — Deterministic prediction export & `v2` manifests for WP-17 and WP-18.
- `python training/provenance/backfill_historical_runs.py` & `python ai/bifm/canonical_registry.py` — Syncs 12 historical run records, `models/registry.json`, and `models/model_cards/*.json`.
- `python training/external_validation/run_wp34_scientific_closure.py` — Reproduces unfiltered SKEMPI `v1->v2` EDALE, BIOMD49/10 SBML simulation fits, cross-species protein/orthogroup bootstrap CIs, and 3-seed Human tournament with Holm-Bonferroni correction.

---

## 4. Verification Command Suite

```powershell
$env:PYTHONPATH="."
python -m pytest tests/backend/ -v
python -m pytest tests/backend/benchmarks/test_wp32_statistical_and_artifact_integrity.py tests/backend/provenance/test_wp33_provenance_lineage.py -v
python -m bandit -r services/api/ -ll
python -m black --check services/api
python -m flake8 ai benchmarks packages services training tests --count --select=E9,F63,F7,F82 --show-source --statistics
npx prettier --check "**/*.{ts,tsx,md,json}"
npm --prefix apps/web run build
npm audit --audit-level=high
```

For WP-35 distributed runtime verification against live PostgreSQL 16, Redis 7, and S3/MinIO:

```powershell
$env:PROTEA_REQUIRE_LIVE_INFRA="1"
$env:DATABASE_URL="postgresql://protea_user:dev_only_change_me@localhost:5432/protea"
$env:BIEL_ENABLE_REDIS_QUEUE="true"
$env:REDIS_URL="redis://localhost:6379/0"
$env:MINIO_ENDPOINT="127.0.0.1:9000"
python -m pytest tests/integration/ -v
```
