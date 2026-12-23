"""
WP-27: SAII Genuine Structural Validation — True Blind Unbound Docking vs Native-Pose Ranking.

Critically separates two distinct tasks:
  1. Task A (`native_pose_decoy_ranking`): Retains WP-18 15-complex benchmark where unbound
     monomers are superposed onto bound chains before perturbation.
  2. Task B (`genuine_blind_unbound_docking`): NEVER reads native bound coordinates during
     candidate generation. Centers raw unbound monomers independently at the origin, samples
     global Fibonacci-sphere + SO(3) rigid-body docking poses + clash-free surface contact
     translation search (180 candidates per complex across 5 held-out structural families),
     and ranks strictly with blind scoring functions (Geometric BSA/Contacts, Classical
     Interface Physics, SE(3)-Invariant EGNN, and Clash-Filtered Hybrid EGNN+Physics).
     Bound crystal is accessed ONLY during post-hoc CAPRI DockQ/Fnat/iRMSD/lRMSD evaluation.
"""

from __future__ import annotations

import gzip
import json
import math
import os
import sys
import time
from typing import Any, Dict, List, Tuple

import numpy as np
import torch
from scipy.spatial.distance import cdist
from scipy.stats import spearmanr

sys.path.insert(0, os.path.abspath("."))

from ai.structure_intelligence.equivariant_gnn import (
    InterfaceEGNNDockQScorer,
    build_interface_residue_graph,
)
from ai.structure_intelligence.geometry import (
    compute_interface_geometry,
    evaluate_complex_dockq,
    parse_pdb_atoms_by_chain,
)
from benchmarks.core.artifact_integrity import (
    sha256_file,
    write_immutable_benchmark_manifest,
    write_per_example_predictions,
)
from training.external_validation.run_wp08_independent_benchmarks import (
    _atoms_to_pdb,
    _blind_interface_energy,
    _extract_chain_ca_sequence,
)
from training.structure.run_wp18_saii_v2 import (
    _UNBOUND_COMPLEXES_15,
    _capri_tier,
    _random_rotation_matrix,
)


def _center_atoms_origin(atoms: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    com = np.mean([a["coord"] for a in atoms], axis=0)
    out = []
    for a in atoms:
        na = dict(a)
        na["coord"] = a["coord"] - com
        out.append(na)
    return out


def _renumber_to_bound_resseqs(
    unb_atoms: List[Dict[str, Any]],
    bound_atoms: List[Dict[str, Any]],
) -> List[Dict[str, Any]]:
    """
    Maps unbound monomer residue numbers to bound sequence numbering by amino-acid sequence alignment
    ONLY (zero bound 3D coordinates are read or used for alignment/placement!).
    """
    from Bio.Align import PairwiseAligner

    seq_u, rseq_u, _ = _extract_chain_ca_sequence(unb_atoms)
    seq_b, rseq_b, _ = _extract_chain_ca_sequence(bound_atoms)
    aligner = PairwiseAligner()
    aligner.mode = "local" if abs(len(seq_u) - len(seq_b)) > 15 else "global"
    aligner.match_score = 5.0
    aligner.mismatch_score = -4.0
    aligner.open_gap_score = -10.0
    aligner.extend_gap_score = -0.5
    aln = next(iter(aligner.align(seq_u, seq_b)))
    res_remap: Dict[int, int] = {}
    for (us, ue), (bs, be) in zip(aln.aligned[0], aln.aligned[1]):
        for ku, kb in zip(range(us, ue), range(bs, be)):
            res_remap[rseq_u[ku]] = rseq_b[kb]
    out = []
    for a in unb_atoms:
        rs = int(a["res_seq"])
        if rs in res_remap:
            na = dict(a)
            na["res_seq"] = res_remap[rs]
            out.append(na)
    return out


def _fibonacci_sphere(n_pts: int) -> np.ndarray:
    indices = np.arange(0, n_pts, dtype=np.float64) + 0.5
    phi = np.arccos(1.0 - 2.0 * indices / n_pts)
    theta = math.pi * (1.0 + 5.0 ** 0.5) * indices
    return np.column_stack([np.sin(phi) * np.cos(theta), np.sin(phi) * np.sin(theta), np.cos(phi)])


def _blind_place_ligand_surface_contact(
    ca_rec: np.ndarray,
    ca_lig_rot: np.ndarray,
    approach_dir: np.ndarray,
) -> np.ndarray:
    """
    Slides rotated ligand along `approach_dir` from outside receptor into tangent contact
    purely using receptor/ligand unbound geometry (no bound reference!).
    """
    # Compute projection radii along approach_dir
    proj_rec = ca_rec @ approach_dir
    proj_lig = ca_lig_rot @ (-approach_dir)
    max_r_rec = float(np.max(proj_rec))
    max_r_lig = float(np.max(proj_lig))
    dist_center = max_r_rec + max_r_lig + 4.0

    # Refine translation distance by binary/grid search so min CA-CA distance lands in [4.5, 6.2] A (surface contact!)
    best_d = dist_center
    for d in np.linspace(max(6.0, dist_center - 14.0), dist_center + 2.0, 20):
        shifted = ca_lig_rot + approach_dir * d
        min_d = float(np.min(cdist(ca_rec, shifted)))
        if 4.6 <= min_d <= 6.5:
            best_d = float(d)
            break
        if min_d > 4.6:
            best_d = float(d)
    return approach_dir * best_d


def main() -> None:
    t0 = time.time()
    rng = np.random.default_rng(42)

    ckpt_path = "models/checkpoints/saii_v2_egnn.pt"
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    egnn = InterfaceEGNNDockQScorer(node_in_dim=26, hidden_dim=64, num_layers=3)
    egnn.load_state_dict(ckpt["model_state_dict"])
    egnn.eval()
    sha_egnn = sha256_file(ckpt_path)

    test_rows = [r for r in _UNBOUND_COMPLEXES_15 if r[8] == "test"]
    sphere_dirs = _fibonacci_sphere(36)  # 36 uniform global approach vectors * 5 SO(3) spins = 180 blind poses

    complex_results: List[Dict[str, Any]] = []
    pred_records: List[Dict[str, Any]] = []

    for bound_id, ba, bb, unb_a, ca, unb_b, cb, fam, _split in test_rows:
        with gzip.open(f"datasets/raw/pdb/{bound_id}.pdb.gz", "rt", encoding="latin1") as bf:
            bound_chains = parse_pdb_atoms_by_chain(bf.read())
        with gzip.open(f"datasets/raw/pdb_unbound/{unb_a}.pdb.gz", "rt", encoding="latin1") as af:
            unb_a_chains = parse_pdb_atoms_by_chain(af.read())
        with gzip.open(f"datasets/raw/pdb_unbound/{unb_b}.pdb.gz", "rt", encoding="latin1") as bbf:
            unb_b_chains = parse_pdb_atoms_by_chain(bbf.read())

        # Sequence renumbering ONLY (zero bound coordinates used!) + independent origin centering
        rec_unb = _center_atoms_origin(_renumber_to_bound_resseqs(unb_a_chains[ca], bound_chains[ba]))
        lig_unb = _center_atoms_origin(_renumber_to_bound_resseqs(unb_b_chains[cb], bound_chains[bb]))

        rec_ca = np.vstack([a["coord"] for a in rec_unb if a["atom"] == "CA"])
        lig_ca = np.vstack([a["coord"] for a in lig_unb if a["atom"] == "CA"])
        rec_pdb_lines = _atoms_to_pdb(rec_unb, ba)
        ref_pdb = "\n".join(_atoms_to_pdb(bound_chains[ba], ba) + _atoms_to_pdb(bound_chains[bb], bb)) + "\n"

        poses: List[Dict[str, Any]] = []
        pose_idx = 0
        for s_dir in sphere_dirs:
            for _spin in range(5):
                R = _random_rotation_matrix(rng)
                lig_ca_rot = lig_ca @ R.T
                shift = _blind_place_ligand_surface_contact(rec_ca, lig_ca_rot, s_dir)
                lig_posed = []
                for a in lig_unb:
                    na = dict(a)
                    na["coord"] = a["coord"] @ R.T + shift
                    lig_posed.append(na)

                pose_pdb = "\n".join(rec_pdb_lines + _atoms_to_pdb(lig_posed, bb)) + "\n"
                geom = compute_interface_geometry(pose_pdb, chain_a=ba, chain_b=bb)
                phys_e = _blind_interface_energy(geom)
                geom_bsa_score = float(geom["bsa_estimate_A2"]) - 250.0 * float(geom["steric_clash_count"])
                graph = build_interface_residue_graph(rec_unb, lig_posed)
                gs = torch.tensor([
                    min(50.0, float(geom["residue_contact_count"])) / 50.0,
                    min(20.0, float(geom["hydrogen_bond_count"])) / 20.0,
                    min(25.0, float(geom["hydrophobic_contact_count"])) / 25.0,
                    min(20.0, float(geom["steric_clash_count"])) / 20.0,
                ], dtype=torch.float32)
                with torch.no_grad():
                    egnn_s = float(egnn(graph["node_feat"], graph["coords"], graph["edge_index"], graph["edge_type"], gs).item())

                # Clash-aware Hybrid EGNN + Physics score
                clash_pen = 0.05 * min(20, int(geom["steric_clash_count"]))
                norm_phys = max(-1.0, min(1.0, -phys_e / 80.0))
                hyb_s = 0.60 * egnn_s + 0.40 * (0.5 * (norm_phys + 1.0)) - clash_pen

                # Post-hoc reference evaluation (ONLY after pose generation & scoring!)
                dq = evaluate_complex_dockq(pose_pdb, ref_pdb, chain_a=ba, chain_b=bb)
                poses.append({
                    "pose_idx": pose_idx,
                    "dockq": float(dq["DockQ"]),
                    "fnat": float(dq["F_nat"]),
                    "irmsd": float(dq["iRMSD"]),
                    "lrmsd": float(dq["lRMSD"]),
                    "capri_tier": _capri_tier(float(dq["DockQ"])),
                    "geom_bsa_score": geom_bsa_score,
                    "phys_energy": phys_e,
                    "egnn_score": egnn_s,
                    "hybrid_score": hyb_s,
                    "clashes": int(geom["steric_clash_count"]),
                    "contacts": int(geom["residue_contact_count"]),
                })
                pred_records.append({
                    "pair_id": f"{bound_id}_pose_{pose_idx:03d}",
                    "complex_id": bound_id,
                    "structural_family": fam,
                    "pose_idx": pose_idx,
                    "dockq_true": float(dq["DockQ"]),
                    "fnat": float(dq["F_nat"]),
                    "irmsd": float(dq["iRMSD"]),
                    "lrmsd": float(dq["lRMSD"]),
                    "y_prob": round(hyb_s, 6),
                    "egnn_score": round(egnn_s, 6),
                    "phys_energy": round(phys_e, 4),
                    "model_id": "saii_v2_egnn",
                    "checkpoint_sha256": sha_egnn,
                    "split_name": "blind_unbound_heldout_structural_family",
                    "seed": 42,
                    "provenance_ref": f"RCSB:{bound_id}<-{unb_a}+{unb_b}",
                })
                pose_idx += 1

        by_rand = poses[0]
        by_bsa = sorted(poses, key=lambda r: r["geom_bsa_score"], reverse=True)
        by_phys = sorted(poses, key=lambda r: r["phys_energy"])
        by_egnn = sorted(poses, key=lambda r: r["egnn_score"], reverse=True)
        by_hyb = sorted(poses, key=lambda r: r["hybrid_score"], reverse=True)
        dqs = [p["dockq"] for p in poses]
        best_oracle = max(poses, key=lambda r: r["dockq"])

        complex_results.append({
            "bound_id": bound_id,
            "unbound_ids": [unb_a, unb_b],
            "structural_family": fam,
            "poses_generated": len(poses),
            "oracle_best_dockq": round(best_oracle["dockq"], 4),
            "oracle_best_lrmsd": round(best_oracle["lrmsd"], 4),
            "unranked_first_dockq": round(by_rand["dockq"], 4),
            "geom_bsa_top1_dockq": round(by_bsa[0]["dockq"], 4),
            "geom_bsa_top5_best_dockq": round(max(r["dockq"] for r in by_bsa[:5]), 4),
            "physics_top1_dockq": round(by_phys[0]["dockq"], 4),
            "physics_top5_best_dockq": round(max(r["dockq"] for r in by_phys[:5]), 4),
            "physics_top10_best_dockq": round(max(r["dockq"] for r in by_phys[:10]), 4),
            "egnn_top1_dockq": round(by_egnn[0]["dockq"], 4),
            "egnn_top5_best_dockq": round(max(r["dockq"] for r in by_egnn[:5]), 4),
            "hybrid_top1_dockq": round(by_hyb[0]["dockq"], 4),
            "hybrid_top5_best_dockq": round(max(r["dockq"] for r in by_hyb[:5]), 4),
            "hybrid_top10_best_dockq": round(max(r["dockq"] for r in by_hyb[:10]), 4),
            "spearman_dockq": {
                "geom_bsa": round(float(spearmanr(dqs, [p["geom_bsa_score"] for p in poses]).statistic or 0.0), 4),
                "physics": round(float(spearmanr(dqs, [-p["phys_energy"] for p in poses]).statistic or 0.0), 4),
                "egnn": round(float(spearmanr(dqs, [p["egnn_score"] for p in poses]).statistic or 0.0), 4),
                "hybrid": round(float(spearmanr(dqs, [p["hybrid_score"] for p in poses]).statistic or 0.0), 4),
            },
        })
        print(
            f"[WP-27 Blind] {bound_id} ({fam}): oracle={best_oracle['dockq']:.3f} | "
            f"phys_t5={complex_results[-1]['physics_top5_best_dockq']:.3f} | "
            f"egnn_t5={complex_results[-1]['egnn_top5_best_dockq']:.3f} | "
            f"hyb_t5={complex_results[-1]['hybrid_top5_best_dockq']:.3f}",
            flush=True,
        )

    def _agg(key: str) -> float:
        return round(float(np.mean([c[key] for c in complex_results])), 4)

    pred_path, pred_sha, pred_n = write_per_example_predictions("wp27_saii_blind_docking", pred_records)
    report = {
        "wp": "WP-27",
        "title": "SAII Genuine Blind Unbound Docking Benchmark (Zero Bound Coordinates in Pose Sampling)",
        "protocol_distinction": (
            "Explicitly separates WP-18 native-pose-initialized decoy ranking from genuine blind docking "
            "where unbound chains are independently centered at the origin and placed via global 36-direction "
            "Fibonacci sphere + Haar SO(3) rigid-body sampling without reading native bound coordinates."
        ),
        "heldout_complexes_count": len(complex_results),
        "poses_per_complex": 180,
        "summary": {
            "oracle_mean_best_dockq": _agg("oracle_best_dockq"),
            "oracle_mean_best_lrmsd": _agg("oracle_best_lrmsd"),
            "unranked_baseline_top1_dockq": _agg("unranked_first_dockq"),
            "geom_bsa_baseline": {
                "mean_top1_dockq": _agg("geom_bsa_top1_dockq"),
                "mean_top5_best_dockq": _agg("geom_bsa_top5_best_dockq"),
                "mean_spearman_dockq": round(float(np.mean([c["spearman_dockq"]["geom_bsa"] for c in complex_results])), 4),
            },
            "classical_physics_energy": {
                "mean_top1_dockq": _agg("physics_top1_dockq"),
                "mean_top5_best_dockq": _agg("physics_top5_best_dockq"),
                "mean_top10_best_dockq": _agg("physics_top10_best_dockq"),
                "mean_spearman_dockq": round(float(np.mean([c["spearman_dockq"]["physics"] for c in complex_results])), 4),
            },
            "saii_v2_egnn": {
                "mean_top1_dockq": _agg("egnn_top1_dockq"),
                "mean_top5_best_dockq": _agg("egnn_top5_best_dockq"),
                "mean_spearman_dockq": round(float(np.mean([c["spearman_dockq"]["egnn"] for c in complex_results])), 4),
            },
            "saii_v2_hybrid_clash_filtered": {
                "mean_top1_dockq": _agg("hybrid_top1_dockq"),
                "mean_top5_best_dockq": _agg("hybrid_top5_best_dockq"),
                "mean_top10_best_dockq": _agg("hybrid_top10_best_dockq"),
                "mean_spearman_dockq": round(float(np.mean([c["spearman_dockq"]["hybrid"] for c in complex_results])), 4),
            },
        },
        "complexes": complex_results,
        "predictions_path": pred_path,
        "predictions_sha256": pred_sha,
        "prediction_rows": pred_n,
        "elapsed_seconds": round(time.time() - t0, 2),
    }

    os.makedirs("benchmarks/reports", exist_ok=True)
    out_path = "benchmarks/reports/wp27_saii_blind_docking.json"
    with open(out_path, "w", encoding="utf-8", newline="\n") as f:
        f.write(json.dumps(report, indent=2) + "\n")

    write_immutable_benchmark_manifest(
        "wp27_saii_blind_docking",
        out_path,
        [pred_path],
        ["benchmarks/reports/wp18_saii_v2_structure.json"],
        [ckpt_path],
        ["datasets/provenance/external_sources_manifest.json"],
    )
    print(f"Saved WP-27 report -> {out_path} in {report['elapsed_seconds']}s", flush=True)


if __name__ == "__main__":
    main()
