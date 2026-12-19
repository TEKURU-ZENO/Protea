"""
PROTEA WP-06 — End-to-End Real-Input BIEL Replay (Workflows A–F) & Governance Audit Verification
Executes all six BIEL workflows using genuine external experimental inputs from:
  - STRING v12 / UniProtKB HRAS sequence
  - Experimental RCSB PDB 4G0N (HRAS-RAF1 RBD complex crystal structure)
  - Oncogenic BRAF V600E rewiring query
  - HPA Lung + Osimertinib dynamic context
  - SIGNOR-aligned EGFR inhibition causal trace
  - Human-gated EDALE Bayesian assay selection (requires_human_approval=True)
Plus verifies BIEL job idempotency, failure handling, and cryptographic governance hash chaining.
"""

from __future__ import annotations

import gzip
import json
import os
import sys
import tempfile

sys.path.insert(0, os.path.abspath("."))

from ai.bifm.governance import ModelGovernanceRegistry
from benchmarks.core.benchmark_runner import current_git_sha, save_benchmark_report
from benchmarks.core.dataset_loader import dataset_loader
from benchmarks.split_policy import BenchmarkManifest
from packages.biological_contracts import MaturityLevel
from services.api.biological_execution.jobs import JobManager
from services.api.biological_execution.orchestrator import execution_orchestrator
from services.api.biological_execution.workflows import WORKFLOW_REGISTRY


def main() -> None:
    bundle = dataset_loader.load_species_interactome(9606)
    hras_seq = bundle.sequences.get("HRAS", "")
    with gzip.open("datasets/raw/pdb/4G0N.pdb.gz", "rt", encoding="latin1") as pf:
        pdb_4g0n = pf.read()

    # 1. End-to-end synchronous replay of Workflows A–F on genuine biological inputs
    inputs = {
        "protein_to_interactome": {"protein_a": "HRAS", "protein_b": "BRAF", "sequence_a": hras_seq},
        "structure_to_mechanism": {"protein_a": "HRAS", "protein_b": "RAF1", "complex_pdb": pdb_4g0n},
        "mutation_to_interaction_rewiring": {"gene_symbol": "BRAF", "wildtype_aa": "V", "position": 600, "mutant_aa": "E"},
        "context_to_dynamic_interactome": {"proteins": ["EGFR", "GRB2", "ERBB3", "AKT1"], "tissue": "Lung", "treatment": "Osimertinib"},
        "perturbation_to_mechanism": {"target_protein": "EGFR", "intervention_type": "inhibition", "magnitude": 0.85},
        "hypothesis_to_experiment": {
            "hypotheses": [
                {"hypothesis_id": "H0_MET_bypass", "prior_probability": 0.34},
                {"hypothesis_id": "H1_ERBB3_reactivation", "prior_probability": 0.33},
                {"hypothesis_id": "H2_RAS_downstream", "prior_probability": 0.33},
            ]
        },
    }

    workflow_records = {}
    per_workflow_rows = []
    for wf_name, payload in inputs.items():
        art = execution_orchestrator.run_sync(wf_name, payload)
        workflow_records[wf_name] = {
            "artifact_id": art.artifact_id,
            "content_sha256": art.provenance.content_sha256,
            "evidence_class": art.provenance.evidence_class.value,
            "summary": art.summary,
        }
        per_workflow_rows.append(
            {
                "workflow_name": wf_name,
                "artifact_id": art.artifact_id,
                "content_sha256": art.provenance.content_sha256,
                "summary": art.summary,
            }
        )

    # Assert real 3D coordinate geometry ran cleanly on experimental RCSB PDB 4G0N
    art_4g0n = execution_orchestrator.run_sync("structure_to_mechanism", inputs["structure_to_mechanism"])
    geom_4g0n = art_4g0n.payload["structural_interface"]["coordinate_geometry"]
    assert geom_4g0n["coordinate_geometry_available"] is True
    assert geom_4g0n["residue_contact_count"] > 0

    # Assert human-approval gate enforced on Workflow F
    art_f = execution_orchestrator.run_sync("hypothesis_to_experiment", inputs["hypothesis_to_experiment"])
    rec_exp = art_f.payload["recommended_experiment"]
    assert rec_exp["requires_human_approval"] is True
    assert rec_exp["approved"] is False

    # 2. Isolated BIEL durable job idempotency & governance tamper-evidence audit
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
        jm = JobManager(max_workers=2, db_path=os.path.join(tmp, "jobs.db"))
        j1 = jm.submit(
            "hypothesis_to_experiment",
            inputs["hypothesis_to_experiment"],
            WORKFLOW_REGISTRY["hypothesis_to_experiment"]["runner"],
            idempotency_key="wp06-idemp-key-1",
        )
        j2 = jm.submit(
            "hypothesis_to_experiment",
            inputs["hypothesis_to_experiment"],
            WORKFLOW_REGISTRY["hypothesis_to_experiment"]["runner"],
            idempotency_key="wp06-idemp-key-1",
        )
        assert j1.job_id == j2.job_id
        jm._executor.shutdown(wait=True)

        gov = ModelGovernanceRegistry(db_path=os.path.join(tmp, "gov.db"))
        # Anonymous reviewer must be rejected
        anon_blocked = False
        try:
            gov.promote_maturity(
                "unified_bifm_v1",
                MaturityLevel.L3_INDEPENDENTLY_VALIDATED,
                approved_by="anonymous",
                rationale="Attempting anonymous promotion",
                evidence_tier="leakage_free_external_multimodal_benchmark",
                dataset_version="STRING_v12",
                benchmark_version="WP-05",
            )
        except ValueError:
            anon_blocked = True
        assert anon_blocked is True

        gov.promote_maturity(
            "unified_bifm_v1",
            MaturityLevel.L3_INDEPENDENTLY_VALIDATED,
            approved_by="Dr.A.Researcher",
            rationale="Verified zero-leakage WP-05 benchmark + external HPA/Mouse transfer",
            evidence_tier="leakage_free_external_multimodal_benchmark",
            dataset_version="STRING_v12+HPA_v24",
            benchmark_version="wp05_v2",
        )
        gov.rollback_maturity("unified_bifm_v1", approved_by="ReleaseEng.B", rationale="Verify rollback chain link")
        chain_check = gov.verify_audit_chain()
        assert chain_check["chain_intact"] is True
        assert chain_check["events_verified"] == 2

    metrics = {
        "workflows_a_to_f_replayed": workflow_records,
        "rcsb_4g0n_hras_raf1_geometry": {
            "residue_contact_count": geom_4g0n["residue_contact_count"],
            "hydrogen_bond_count": geom_4g0n["hydrogen_bond_count"],
            "bsa_estimate_A2": geom_4g0n["bsa_estimate_A2"],
        },
        "job_idempotency_verified": True,
        "human_approval_gate_verified": True,
        "anonymous_reviewer_blocked": True,
        "governance_hash_chain_verified": chain_check,
    }

    manifest = BenchmarkManifest(
        benchmark_id="wp06_biel_replay_and_governance_audit",
        benchmark_version="1.0.0",
        git_commit_sha=current_git_sha(),
        dataset_versions={"RCSB_4G0N": "crystal", "STRING_v12_Human": bundle.version},
        dataset_manifest_hashes={bundle.dataset_id: bundle.manifest_sha256},
        protein_identifier_mapping_version="canonical_isoform_stripped",
        split_definition="end_to_end_real_input_replay",
        homology_cluster_version="n/a",
        negative_sampling_policy="n/a",
        model_id="biel_orchestrator_and_governance_v2",
        model_checkpoint_hash="cryptographic_audit_chain_verified",
        hyperparameters={},
        random_seed=42,
        hardware_and_software_versions={"biel": "1.0.0"},
        metrics=metrics,
        evidence_tier="integration_and_governance_verification",
    )
    out = save_benchmark_report(
        "wp06_biel_governance_release_audit.json",
        manifest,
        per_example_records=per_workflow_rows,
        replay_command="python training/external_validation/run_wp06_biel_replay.py",
    )
    print("Saved WP-06 audit report:", out)
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
