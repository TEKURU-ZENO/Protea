"""
PROTEA WP-04 — Simulation (CSE) & Historical Experimental Discovery (EDALE) Benchmark Runner
Executes:
  1. BioModels BIOMD0000000010 (Kholodenko 2000) multi-parameter recovery, profile likelihood,
     noise sensitivity (0%, 3%, 8%), and LSODA vs RK45 vs Radau solver comparison.
  2. EDALE chronological discovery replay across 16 real SKEMPI 2.0 complex experimental series
     comparing EDALE Cost-Adjusted EIG, Uncertainty Sampling, Lowest-Cost, and Uniform Random.
"""

from __future__ import annotations

import json
import os
import sys

sys.path.insert(0, os.path.abspath("."))

from ai.cellular_simulation.validation.v2_suite import CellularSimulationV2Suite
from ai.experimental_design.engine import edale_engine
from benchmarks.core.benchmark_runner import current_git_sha, save_benchmark_report
from benchmarks.core.dataset_loader import dataset_loader
from benchmarks.split_policy import BenchmarkManifest


def main() -> None:
    bundle = dataset_loader.load_species_interactome(9606)
    cse_suite = CellularSimulationV2Suite()
    cse_res = cse_suite.run_wp04_biomd10_experimental_validation()
    edale_res = edale_engine.historical_experimental_discovery_replay()

    per_ep = edale_res.pop("per_episode_records", [])
    metrics = {
        "phase8_cse_biomodels_identifiability": cse_res,
        "phase9_edale_historical_discovery_replay": edale_res,
    }
    manifest = BenchmarkManifest(
        benchmark_id="wp04_cse_and_edale_experimental_validation",
        benchmark_version="2.0.0",
        git_commit_sha=current_git_sha(),
        dataset_versions={
            "BioModels_Kholodenko2000": "BIOMD0000000010",
            "SKEMPI_v2.0": "2.0",
            "SIGNOR_3_Human": "9606",
        },
        dataset_manifest_hashes={bundle.dataset_id: bundle.manifest_sha256},
        protein_identifier_mapping_version="canonical_isoform_stripped",
        split_definition="timepoints_t<=600s_fit_vs_t>600s_heldout + chronological_pmid_masked",
        homology_cluster_version="temporal_chronological_v1",
        negative_sampling_policy="historical_assay_outcomes",
        model_id="cse_v2_and_edale_shannon_eig_v1",
        model_checkpoint_hash="mechanistic_sbml_and_bayesian_eig_no_weights",
        hyperparameters={"noise_levels": [0.0, 0.03, 0.08], "max_rounds": 4},
        random_seed=42,
        hardware_and_software_versions={"solvers": "LSODA,RK45,Radau"},
        metrics=metrics,
        evidence_tier="curated_kinetics_and_historical_replay",
    )
    out = save_benchmark_report(
        "wp04_cse_edale_validation.json",
        manifest,
        per_example_records=per_ep,
        replay_command="python training/external_validation/run_wp04_simulation_and_discovery.py",
    )
    print("Saved WP-04 report:", out)
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
