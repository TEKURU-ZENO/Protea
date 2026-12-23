# PROTEA: Computational Biological Intelligence & Discovery Platform

PROTEA (Protein Relational Organism-wide Topology & Evolutionary Analytics) is a modular computational biology platform spanning protein representation learning, biological knowledge graphs, interactome prediction, pathway analysis, causal perturbation modeling, cellular ODE simulation, experimental design, and tamper-evident model governance.

## Repository Architecture

The repository is structured as a multi-workspace platform connecting Python scientific engines, FastAPI execution services, PostgreSQL/Neo4j/Redis/Qdrant/MinIO infrastructure, and a modular Next.js Biological Discovery Studio:

```text
Protea/
├── ai/                   # Scientific engines: BIFM, PIM-1..10, SAII, CAIE, SBI, CPIE, MTIE, MOEIE, ABDE, CSE, EDALE
├── apps/
│   └── web/              # Modular Next.js 16 / React 19 Biological Discovery Studio (`features/`, `components/`, `lib/`)
├── benchmarks/           # Leakage-resistant evaluation (`core/split_policy.py`, `leakage_auditor.py`, `reports/`)
├── configs/              # Environment YAML configuration (`development.yaml`, `production.yaml`)
├── datasets/             # Tracked raw/processed datasets, SHA-256 manifests (`manifests/`, `provenance/`)
├── docs/                 # Architecture, release notes, audit matrices, and scientific validation reports
├── graph/                # Universal Biological Knowledge Graph (`etl/`, `knowledge_graph/`, `schema/`)
├── infrastructure/       # Docker Compose, Kubernetes manifests, Alembic DB migrations (`migrations/`), monitoring
├── models/               # Canonical model registry (`registry.json`), checkpoints (`.pt`), and model cards (`model_cards/`)
├── packages/             # Shared Python contracts (`biological_contracts/`) and TypeScript packages (`ui/`, `types/`)
├── pipelines/            # Data foundation, FASTA/PDB preprocessing, and multi-omics ETL pipelines
├── scripts/              # Dataset acquisition, GraphSAGE training, and provenance utilities
├── services/
│   └── api/              # FastAPI gateway (`routers/`, `core/security.py`, `biological_execution/` BIEL orchestrator)
├── tests/                # Backend pytest suites (`tests/backend/`)
├── training/             # Reproducible training & external validation runners (`ppi/`, `structure/`, `context/`, `bifm/`, `external_validation/`)
└── validation/           # L0-L4 scientific governance & benchmarking protocol definitions
```

## Quick Start

### Prerequisites

- Docker & Docker Compose
- Python 3.12+ (`pip` / `uv`)
- Node.js v20+ (`npm`)

### 1. Database Schema & Backend Verification

```bash
python -m pip install -r services/api/pyproject.toml
python -m alembic upgrade head
PYTHONPATH=. python -m pytest tests/backend/ -v
```

### 2. Frontend Studio (`apps/web`)

```bash
npm install
npm run build --workspace=apps/web
```

### 3. Full Stack via Docker Compose

```bash
docker compose up --build
```

- **Biological Discovery Studio**: `http://localhost:3000`
- **FastAPI REST Gateway**: `http://localhost:8000/docs`
- **Neo4j Browser**: `http://localhost:7474`
- **MinIO Object Storage**: `http://localhost:9001`
- **Grafana Monitoring**: `http://localhost:3001`

## Scientific Validation & Governance Status

All trained checkpoints carry provisional **L2 (Retrospective Benchmarked)** maturity until prospective external experimental replication and dual-reviewer (`scientific_reviewer` + distinct `release_engineer`) promotion:

- [Phase Completion Matrix](docs/audit/PHASE_COMPLETION_MATRIX.md)
- [Scientific Validation Report (WP-01 through WP-13)](docs/scientific-validation/PHASE_1_TO_11_RELEASE_REPORT.md)
- [Scientific Validation Report (WP-14 through WP-23)](docs/scientific-validation/WP14_TO_23_VALIDATION_REPORT.md)
- [Final Audit & Closure Report (WP-24 through WP-30)](docs/scientific-validation/WP24_TO_30_CLOSURE_REPORT.md)
- [Deployment & Recovery Runbook](docs/ops/DEPLOYMENT_AND_RECOVERY_RUNBOOK.md)
- [Reproduction & Release Notes](docs/release/REPRODUCTION_AND_RELEASE_NOTES.md)
