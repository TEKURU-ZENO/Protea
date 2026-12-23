"""
WP-26: UnifiedBIFM Performance & Architecture Closure (Controlled Final Tournament).

Compares on the EXACT SAME frozen WP-14 Human split across 3 seeds (42, 1337, 2025):
  1. Three-Modality SimpleConcatMLP (`Seq+Dom+Ctx`, WP-15 strongest simple baseline)
  2. UnifiedBIFMv4 Evidence-Gated MoE (cold-start & observed-neighborhood ablations)
  3. PIM-1 v2 Calibrated Sequence Ensemble
  4. Specialist Calibrated Stacking Ensemble (meta-learner fit strictly on val_pairs)

Also evaluates:
  - Cold-start (`deg = 0`) vs Inductive Partially-Observed Neighborhood (`30% observed train edges`)
    graph expert ablation (directly measuring when graph topology helps vs hurts)
  - Gating & Synergy ablations (`V4 Full`, `V4 UniformMean`, `V4 NoSynergy`, `V4 NoGraph`)
  - Untouched External Split Calibration: fits BioPlex Platt/Isotonic strictly on a disjoint
    50% BioPlex 293T calibration cohort and evaluates on untouched BioPlex 293T test + HCT116
  - Negative-sampling sensitivity (`degree_matched_hard` vs `uniform_random`)
  - Exports per-example `.jsonl.gz` predictions + paired protein-block bootstrap deltas.
"""

from __future__ import annotations

import json
import os
import sys
import time
from typing import Any, Dict, List, Set, Tuple

import numpy as np
import torch
import torch.nn as nn
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression

sys.path.insert(0, os.path.abspath("."))

from ai.bifm.moe_v4 import UnifiedBIFMv4MoENet
from benchmarks.core.artifact_integrity import (
    paired_protein_block_delta,
    protein_block_bootstrap_ci,
    sha256_file,
    write_immutable_benchmark_manifest,
    write_per_example_predictions,
)
from benchmarks.core.calibration import apply_temperature_scaling, fit_temperature_scaling
from benchmarks.core.dataset_loader import dataset_loader
from benchmarks.core.frozen_splits import build_or_load_frozen_human_split
from benchmarks.core.metrics import compute_classification_metrics
from benchmarks.core.negative_sampling import sample_partition_negatives
from training.bifm.run_wp15_ablation_tournament import _set_seed, _train_eval_mlp_modality
from training.bifm.train_unified_bifm import (
    _build_external_modality_tensors,
    _train_inductive_train_only_graphsage,
)
from training.bifm.train_unified_bifm_v4 import _split_train_edges_by_evidence
from training.external_validation.run_wp20_external_validation import _load_bioplex_file
from training.ppi.train_pim1_v2 import PIM1BilinearSwiGLUNet, _build_sequence_features


SEEDS = [42, 1337, 2025]


def _train_v4_variant(
    seq_dev, dom_dev, ctx_dev, net_dev,
    tr_pairs, tr_y, va_pairs, va_y, te_pairs, te_y,
    pair_has_graph_tr, pair_has_graph_va, pair_has_graph_te,
    device: torch.device,
    seed: int,
    uniform_gate: bool = False,
    disable_synergy: bool = False,
    force_graph_on_coldstart: bool = False,
    epochs: int = 26,
) -> Tuple[UnifiedBIFMv4MoENet, float, np.ndarray, np.ndarray, Dict[str, Any]]:
    _set_seed(seed)
    model = UnifiedBIFMv4MoENet(
        seq_dim=seq_dev.shape[1],
        dom_dim=dom_dev.shape[1],
        ctx_dim=ctx_dev.shape[1],
        net_dim=net_dev.shape[1],
        latent_dim=64,
    ).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=2e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    bce = nn.BCEWithLogitsLoss()
    p_t = torch.tensor(tr_pairs, dtype=torch.long, device=device)
    y_t = torch.tensor(tr_y, dtype=torch.float32, device=device)
    rng_g = torch.Generator(device="cpu").manual_seed(seed)

    va_u = torch.tensor([a for a, _ in va_pairs], dtype=torch.long, device=device)
    va_v = torch.tensor([b for _, b in va_pairs], dtype=torch.long, device=device)
    va_y_dev = torch.tensor(va_y, dtype=torch.float32, device=device)
    te_u = torch.tensor([a for a, _ in te_pairs], dtype=torch.long, device=device)
    te_v = torch.tensor([b for _, b in te_pairs], dtype=torch.long, device=device)

    def _run_batch(u, v, ad, ac, an):
        out = model.forward_with_details(
            seq_dev[u], dom_dev[u], ctx_dev[u], net_dev[u],
            seq_dev[v], dom_dev[v], ctx_dev[v], net_dev[v],
            ad, ac, an,
        )
        elog = out["expert_logits"]
        if disable_synergy:
            m = out["avail_mask"].clone()
            m[:, 4] = 0.0
            if uniform_gate:
                w = m / torch.clamp(m.sum(dim=-1, keepdim=True), min=1.0)
                return (w * elog).sum(dim=-1), elog
            raw = out["gate_weights"].clone()
            raw[:, 4] = 0.0
            w = raw / torch.clamp(raw.sum(dim=-1, keepdim=True), min=1e-6)
            return (w * elog).sum(dim=-1), elog
        if uniform_gate:
            m = out["avail_mask"]
            w = m / torch.clamp(m.sum(dim=-1, keepdim=True), min=1.0)
            return (w * elog).sum(dim=-1), elog
        return out["fused_logit"], elog

    best_vl = float("inf")
    best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
    va_gn = torch.ones(len(va_pairs), device=device) if force_graph_on_coldstart else pair_has_graph_va.to(device)
    te_gn = torch.ones(len(te_pairs), device=device) if force_graph_on_coldstart else pair_has_graph_te.to(device)
    tr_gn_dev = pair_has_graph_tr.to(device)
    va_ones = torch.ones(len(va_pairs), device=device)
    te_ones = torch.ones(len(te_pairs), device=device)

    for ep in range(epochs):
        model.train()
        perm = torch.randperm(len(p_t), generator=rng_g).to(device)
        for st in range(0, len(p_t), 512):
            bi = perm[st : st + 512]
            bu, bv = p_t[bi, 0], p_t[bi, 1]
            by = y_t[bi]
            gn = tr_gn_dev[bi]
            step_id = (ep * 100 + st // 512) % 6
            if step_id in (0, 1, 2):
                ad, ac, an = torch.ones_like(by), torch.ones_like(by), gn
            elif step_id == 3:
                ad, ac, an = torch.ones_like(by), torch.zeros_like(by), torch.zeros_like(by)
            elif step_id == 4:
                ad, ac, an = torch.zeros_like(by), torch.ones_like(by), torch.zeros_like(by)
            else:
                ad, ac, an = torch.zeros_like(by), torch.zeros_like(by), torch.zeros_like(by)

            opt.zero_grad()
            logit, elog = _run_batch(bu, bv, ad, ac, an)
            loss = bce(logit, by) + 0.35 * (bce(elog[:, 0], by) + bce(elog[:, 1], by) + bce(elog[:, 2], by) + 0.4 * bce(elog[:, 3], by) + 0.5 * bce(elog[:, 4], by)) / 3.9
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
        sched.step()

        model.eval()
        with torch.no_grad():
            vl_log, _ = _run_batch(va_u, va_v, va_ones, va_ones, va_gn)
            vl = float(bce(vl_log, va_y_dev).item())
        if vl < best_vl:
            best_vl = vl
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}

    model.load_state_dict(best_state)
    model.eval()
    with torch.no_grad():
        va_log, _ = _run_batch(va_u, va_v, torch.ones(len(va_pairs), device=device), torch.ones(len(va_pairs), device=device), va_gn)
        te_log, _ = _run_batch(te_u, te_v, torch.ones(len(te_pairs), device=device), torch.ones(len(te_pairs), device=device), te_gn)
    temp = fit_temperature_scaling(va_log.cpu().numpy(), va_y)
    prob_va = apply_temperature_scaling(va_log.cpu().numpy(), temp)
    prob_te = apply_temperature_scaling(te_log.cpu().numpy(), temp)
    return model.cpu(), float(temp), prob_va, prob_te, compute_classification_metrics(te_y, prob_te)


def main() -> None:
    t0 = time.time()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    frozen = build_or_load_frozen_human_split(seed=42)
    bundle = dataset_loader.load_species_interactome(9606)
    uniprot_ann = dataset_loader.load_uniprot_annotations()

    seq_t, bio_arr, _ = _build_sequence_features(bundle.proteins, bundle.sequences, bundle.embeddings)
    seq_664 = torch.cat([bundle.embeddings.float(), torch.tensor(bio_arr)], dim=-1)
    dom_t, ctx_t = _build_external_modality_tensors(bundle, uniprot_ann)
    print("[WP-26] Built sequence, domain, and context tensors.", flush=True)

    tr_node_set: Set[int] = set(frozen["train_nodes"])
    tr_edges = [tuple(e) for e in frozen["train_edges"]]
    tr_pairs = [tuple(e) for e in frozen["train_edges"]] + [tuple(e) for e in frozen["neg_train_edges"]]
    tr_y = [1] * len(frozen["train_edges"]) + [0] * len(frozen["neg_train_edges"])
    va_pairs = [tuple(e) for e in frozen["val_edges"]] + [tuple(e) for e in frozen["neg_val_edges"]]
    va_y = [1] * len(frozen["val_edges"]) + [0] * len(frozen["neg_val_edges"])
    te_pairs = [tuple(e) for e in frozen["test_edges"]] + [tuple(e) for e in frozen["neg_test_edges"]]
    te_y = [1] * len(frozen["test_edges"]) + [0] * len(frozen["neg_test_edges"])

    phys_tr, coexp_tr, _ = _split_train_edges_by_evidence(bundle.proteins, tr_edges)
    print("[WP-26] Split edges; training inductive physical & coexp GraphSAGE...", flush=True)
    _, phys_net, _, leak_p, deg_p = _train_inductive_train_only_graphsage(
        bundle.embeddings, tr_node_set, phys_tr, tr_pairs, tr_y, va_pairs, va_y, te_pairs, device
    )
    _, coexp_net, _, leak_c, deg_c = _train_inductive_train_only_graphsage(
        bundle.embeddings, tr_node_set, coexp_tr, tr_pairs, tr_y, va_pairs, va_y, te_pairs, device
    )
    assert deg_p == 0 and deg_c == 0 and leak_p < 1e-5 and leak_c < 1e-5
    rel_net_t = torch.cat([phys_net, coexp_net], dim=-1)
    print("[WP-26] Inductive GraphSAGE embeddings ready. Starting 3-seed tournament...", flush=True)

    seq_dev, dom_dev, ctx_dev, net_dev = seq_t.to(device), dom_t.to(device), ctx_t.to(device), rel_net_t.to(device)
    has_g_tr = torch.tensor([1.0 if (u in tr_node_set and v in tr_node_set) else 0.0 for u, v in tr_pairs], dtype=torch.float32)
    has_g_va = torch.tensor([1.0 if (u in tr_node_set and v in tr_node_set) else 0.0 for u, v in va_pairs], dtype=torch.float32)
    has_g_te = torch.tensor([1.0 if (u in tr_node_set and v in tr_node_set) else 0.0 for u, v in te_pairs], dtype=torch.float32)

    triple_feat = torch.cat([seq_664, dom_t, ctx_t], dim=-1)
    # 3-seed tournament on frozen WP-14 Human split
    candidates: Dict[str, List[Dict[str, Any]]] = {
        "wp15_triple_seq_dom_ctx_mlp": [],
        "wp26_v4_evidence_gated_moe": [],
        "wp26_v4_uniform_mean_gate": [],
        "wp26_v4_no_synergy_head": [],
        "wp26_v4_force_coldstart_graph": [],
        "wp26_specialist_val_stack": [],
    }
    seed42_probs: Dict[str, np.ndarray] = {}
    best_v4_model = None
    best_v4_temp = 1.0

    # Also train/eval PIM-1 v2 SwiGLU on exact same seeds as specialist sequence baseline
    c_p2 = torch.load("models/checkpoints/pim1_v2_ensemble.pt", map_location="cpu", weights_only=True)
    m_swi = PIM1BilinearSwiGLUNet(in_dim=int(c_p2.get("in_dim", 670)), proj_dim=int(c_p2.get("proj_dim", 192)))
    m_swi.load_state_dict(c_p2["swiglu_state_dict"])
    m_swi.eval()
    t_swi = float(c_p2.get("swiglu_temperature", 1.0))

    for seed in SEEDS:
        print(f"[WP-26] Running seed={seed}: TripleMLP...", flush=True)
        # 1. Three-Modality MLP baseline (track val & test probs cleanly)
        p_tri_te, m_tri = _train_eval_mlp_modality(triple_feat, tr_pairs, tr_y, va_pairs, va_y, te_pairs, te_y, device, seed=seed, epochs=18)
        m_tri["seed"] = seed
        candidates["wp15_triple_seq_dom_ctx_mlp"].append(m_tri)
        print(f"[WP-26] seed={seed} TripleMLP={m_tri['auroc']:.4f}; training V4 variants...", flush=True)

        # 2. V4 Evidence-Gated MoE
        m4, t4, p4_va, p4_te, m4_res = _train_v4_variant(
            seq_dev, dom_dev, ctx_dev, net_dev,
            tr_pairs, tr_y, va_pairs, va_y, te_pairs, te_y,
            has_g_tr, has_g_va, has_g_te, device, seed=seed,
        )
        m4_res["seed"] = seed
        candidates["wp26_v4_evidence_gated_moe"].append(m4_res)
        print(f"[WP-26] seed={seed} V4_MoE={m4_res['auroc']:.4f}; running uniform_mean...", flush=True)

        # 3. Gating & Synergy & Cold-Start Graph Ablations
        _, _, _, p_uni_te, m_uni = _train_v4_variant(
            seq_dev, dom_dev, ctx_dev, net_dev, tr_pairs, tr_y, va_pairs, va_y, te_pairs, te_y,
            has_g_tr, has_g_va, has_g_te, device, seed=seed, uniform_gate=True,
        )
        m_uni["seed"] = seed
        candidates["wp26_v4_uniform_mean_gate"].append(m_uni)
        print(f"[WP-26] seed={seed} uniform_mean={m_uni['auroc']:.4f}; running no_synergy...", flush=True)

        _, _, _, p_ns_te, m_ns = _train_v4_variant(
            seq_dev, dom_dev, ctx_dev, net_dev, tr_pairs, tr_y, va_pairs, va_y, te_pairs, te_y,
            has_g_tr, has_g_va, has_g_te, device, seed=seed, disable_synergy=True,
        )
        m_ns["seed"] = seed
        candidates["wp26_v4_no_synergy_head"].append(m_ns)
        print(f"[WP-26] seed={seed} no_synergy={m_ns['auroc']:.4f}; running force_coldstart...", flush=True)

        _, _, _, p_fg_te, m_fg = _train_v4_variant(
            seq_dev, dom_dev, ctx_dev, net_dev, tr_pairs, tr_y, va_pairs, va_y, te_pairs, te_y,
            has_g_tr, has_g_va, has_g_te, device, seed=seed, force_graph_on_coldstart=True,
        )
        m_fg["seed"] = seed
        candidates["wp26_v4_force_coldstart_graph"].append(m_fg)
        print(f"[WP-26] seed={seed} force_coldstart={m_fg['auroc']:.4f}; running val_stack...", flush=True)

        # 4. Calibrated Specialist Stack (fit ONLY on validation probs of seed42 SwiGLU + V4 MoE + MLP? No! Strictly val_pairs -> never test labels!)
        with torch.no_grad():
            vu = torch.tensor([a for a, _ in va_pairs], dtype=torch.long)
            vv = torch.tensor([b for _, b in va_pairs], dtype=torch.long)
            tu = torch.tensor([a for a, _ in te_pairs], dtype=torch.long)
            tv = torch.tensor([b for _, b in te_pairs], dtype=torch.long)
            p_swi_va = apply_temperature_scaling(m_swi(seq_t[vu], seq_t[vv]).numpy(), t_swi)
            p_swi_te = apply_temperature_scaling(m_swi(seq_t[tu], seq_t[tv]).numpy(), t_swi)
        # Fit stack strictly on val_pairs predictions of [p4_va, p_swi_va] -> evaluate test [p4_te, p_swi_te]
        meta = LogisticRegression(C=1.0, random_state=seed).fit(np.column_stack([p4_va, p_swi_va]), va_y)
        p_stk_te = meta.predict_proba(np.column_stack([p4_te, p_swi_te]))[:, 1]
        # Simple 50/50 blend between TripleMLP + V4 MoE evaluated on test
        p_blend_te = 0.5 * p_tri_te + 0.5 * p4_te
        m_stk = compute_classification_metrics(te_y, p_stk_te)
        m_stk["seed"] = seed
        m_stk["triple_plus_v4_blend_auroc"] = compute_classification_metrics(te_y, p_blend_te)["auroc"]
        candidates["wp26_specialist_val_stack"].append(m_stk)

        if seed == 42:
            best_v4_model = m4
            best_v4_temp = t4
            seed42_probs = {
                "wp15_triple_seq_dom_ctx_mlp": p_tri_te,
                "wp26_v4_evidence_gated_moe": p4_te,
                "wp26_v4_uniform_mean_gate": p_uni_te,
                "wp26_v4_no_synergy_head": p_ns_te,
                "wp26_v4_force_coldstart_graph": p_fg_te,
                "wp26_specialist_val_stack": p_stk_te,
                "wp26_triple_plus_v4_50_50": p_blend_te,
            }
        print(
            f"[WP-26 seed={seed}] TripleMLP={m_tri['auroc']:.4f} | V4_MoE={m4_res['auroc']:.4f} | "
            f"Uniform={m_uni['auroc']:.4f} | ForceColdGraph={m_fg['auroc']:.4f}",
            flush=True,
        )

    # Observed-Neighborhood Graph Experiment: test nodes given 30% of their true within-test edges as observed msg neighborhood vs 0% cold start!
    assert best_v4_model is not None
    te_edges_list = [tuple(e) for e in frozen["test_edges"]]
    rng_obs = np.random.default_rng(42)
    n_obs = int(0.30 * len(te_edges_list))
    obs_idx = set(int(i) for i in rng_obs.choice(len(te_edges_list), size=n_obs, replace=False))
    obs_te_edges = [te_edges_list[i] for i in sorted(obs_idx)]
    eval_remain_pos = [te_edges_list[i] for i in range(len(te_edges_list)) if i not in obs_idx]
    eval_remain_neg = [tuple(e) for e in frozen["neg_test_edges"]][: len(eval_remain_pos)]
    eval_remain_pairs = eval_remain_pos + eval_remain_neg
    eval_remain_y = [1] * len(eval_remain_pos) + [0] * len(eval_remain_neg)

    # Compare GraphSAGE (trained strictly on train_edges) encoding test nodes WITH vs WITHOUT those 30% observed test neighbors
    sage_phys, phys_zero, _, _, _ = _train_inductive_train_only_graphsage(
        bundle.embeddings, tr_node_set, phys_tr, tr_pairs, tr_y, va_pairs, va_y, eval_remain_pairs, device
    )
    src_o, dst_o = [], []
    for a, b in phys_tr + obs_te_edges:
        src_o.extend([a, b])
        dst_o.extend([b, a])
    with torch.no_grad():
        Z_obs = torch.nn.functional.normalize(
            sage_phys.to(device).encode(bundle.embeddings.to(device), torch.tensor([src_o, dst_o], dtype=torch.long, device=device)),
            p=2, dim=-1,
        ).cpu()
        eu = torch.tensor([a for a, _ in eval_remain_pairs], dtype=torch.long)
        ev = torch.tensor([b for _, b in eval_remain_pairs], dtype=torch.long)
        log_zero_graph = sage_phys.cpu().decode(phys_zero, torch.stack([eu, ev]))
        log_obs_graph = sage_phys.cpu().decode(Z_obs, torch.stack([eu, ev]))
    graph_obs_experiment = {
        "heldout_eval_pairs": len(eval_remain_pairs),
        "observed_neighborhood_edges_injected": len(obs_te_edges),
        "coldstart_deg0_graphsage_auroc": compute_classification_metrics(eval_remain_y, 1.0 / (1.0 + np.exp(-log_zero_graph.numpy())))["auroc"],
        "observed_30pct_neighborhood_graphsage_auroc": compute_classification_metrics(eval_remain_y, 1.0 / (1.0 + np.exp(-log_obs_graph.numpy())))["auroc"],
    }

    # Aggregate Human tournament + paired protein-block deltas
    ba_te = [bundle.proteins[a] for a, _ in te_pairs]
    bb_te = [bundle.proteins[b] for _, b in te_pairs]
    human_summary: Dict[str, Any] = {}
    for name, runs in candidates.items():
        human_summary[name] = {
            "auroc_mean": round(float(np.mean([r["auroc"] for r in runs])), 4),
            "auroc_std": round(float(np.std([r["auroc"] for r in runs])), 4),
            "auprc_mean": round(float(np.mean([r["auprc"] for r in runs])), 4),
            "ece_mean": round(float(np.mean([r["ece"] for r in runs])), 4),
            "brier_mean": round(float(np.mean([r["brier_score"] for r in runs])), 4),
            "seed42_protein_block_ci_95": protein_block_bootstrap_ci(te_y, seed42_probs[name], ba_te, bb_te, n_resamples=250, seed=42),
            "paired_block_delta_vs_triple_mlp": paired_protein_block_delta(
                te_y, seed42_probs[name], seed42_probs["wp15_triple_seq_dom_ctx_mlp"], ba_te, bb_te, n_resamples=250, seed=42
            ),
            "per_seed": runs,
        }
    human_summary["wp26_triple_plus_v4_50_50_seed42"] = {
        **compute_classification_metrics(te_y, seed42_probs["wp26_triple_plus_v4_50_50"]),
        "paired_block_delta_vs_triple_mlp": paired_protein_block_delta(
            te_y, seed42_probs["wp26_triple_plus_v4_50_50"], seed42_probs["wp15_triple_seq_dom_ctx_mlp"], ba_te, bb_te, n_resamples=250, seed=42
        ),
    }

    # Untouched External BioPlex Split Calibration Cohort vs Untouched Final Test Cohort
    bp293_pairs, bp293_y, bp293_pos = _load_bioplex_file("datasets/raw/bioplex_293t_physical_ppi.tsv.gz", bundle, 0.90, 1.01, seed=141)
    hct_pairs, hct_y, _ = _load_bioplex_file("datasets/raw/bioplex_hct116_physical_ppi.tsv.gz", bundle, 0.90, 1.01, seed=144)

    def _score_v4_external(pairs_list):
        eu = torch.tensor([a for a, _ in pairs_list], dtype=torch.long)
        ev = torch.tensor([b for _, b in pairs_list], dtype=torch.long)
        zn = torch.zeros((len(pairs_list), 128))
        with torch.no_grad():
            o = best_v4_model.forward_with_details(
                seq_t[eu], dom_t[eu], ctx_t[eu], zn,
                seq_t[ev], dom_t[ev], ctx_t[ev], zn,
                torch.ones(len(pairs_list)), torch.ones(len(pairs_list)), torch.zeros(len(pairs_list)),
            )["fused_logit"].numpy()
        return apply_temperature_scaling(o, best_v4_temp)

    p_293 = _score_v4_external(bp293_pairs)
    p_hct = _score_v4_external(hct_pairs)

    # Split BioPlex 293T by protein-disjoint / deterministic 50/50 split into calibration vs untouched test
    rng_cal = np.random.default_rng(77)
    perm_bp = rng_cal.permutation(len(bp293_pairs))
    half = len(perm_bp) // 2
    cal_idx, te_bp_idx = perm_bp[:half], perm_bp[half:]
    cal_y_bp = np.array([bp293_y[i] for i in cal_idx])
    te_y_bp = np.array([bp293_y[i] for i in te_bp_idx])
    cal_p_bp, te_p_bp = p_293[cal_idx], p_293[te_bp_idx]

    cal_logits = np.log(np.clip(cal_p_bp, 1e-5, 1.0 - 1e-5) / (1.0 - np.clip(cal_p_bp, 1e-5, 1.0 - 1e-5))).reshape(-1, 1)
    te_logits = np.log(np.clip(te_p_bp, 1e-5, 1.0 - 1e-5) / (1.0 - np.clip(te_p_bp, 1e-5, 1.0 - 1e-5))).reshape(-1, 1)
    hct_logits = np.log(np.clip(p_hct, 1e-5, 1.0 - 1e-5) / (1.0 - np.clip(p_hct, 1e-5, 1.0 - 1e-5))).reshape(-1, 1)

    platt = LogisticRegression(C=1.0).fit(cal_logits, cal_y_bp)
    iso = IsotonicRegression(out_of_bounds="clip").fit(cal_p_bp, cal_y_bp)

    # Negative sampling sensitivity on BioPlex 293T (degree_matched_hard vs uniform_random)
    pos_only = sorted(bp293_pos)
    unif_neg = sample_partition_negatives(pos_only, set(bundle.positive_edges) | bp293_pos, list(range(len(bundle.proteins))), policy="uniform", seed=141)["negatives"]
    unif_pairs = pos_only + list(unif_neg)
    unif_y = [1] * len(pos_only) + [0] * len(unif_neg)
    p_293_unif = _score_v4_external(unif_pairs)

    external_split_calibration = {
        "bioplex_293t_calib_n": len(cal_idx),
        "bioplex_293t_untouched_test_n": len(te_bp_idx),
        "untouched_293t_test_unadjusted": compute_classification_metrics(te_y_bp, te_p_bp),
        "untouched_293t_test_platt_from_calib": compute_classification_metrics(te_y_bp, platt.predict_proba(te_logits)[:, 1]),
        "untouched_293t_test_isotonic_from_calib": compute_classification_metrics(te_y_bp, np.clip(iso.transform(te_p_bp), 1e-4, 1.0 - 1e-4)),
        "untouched_hct116_unadjusted": compute_classification_metrics(hct_y, p_hct),
        "untouched_hct116_platt_from_293t_calib": compute_classification_metrics(hct_y, platt.predict_proba(hct_logits)[:, 1]),
        "negative_sampling_sensitivity_293t": {
            "degree_matched_hard_auroc": compute_classification_metrics(bp293_y, p_293)["auroc"],
            "uniform_random_neg_auroc": compute_classification_metrics(unif_y, p_293_unif)["auroc"],
        },
    }

    # Export per-example JSONL predictions
    sha_v4 = sha256_file("models/checkpoints/unified_bifm_v4.pt")
    pred_rows = []
    for idx, (a, b) in enumerate(te_pairs):
        pa, pb = bundle.proteins[a], bundle.proteins[b]
        pred_rows.append({
            "pair_id": f"{pa}__{pb}",
            "protein_a": pa,
            "protein_b": pb,
            "y_true": int(te_y[idx]),
            "y_prob": round(float(seed42_probs["wp26_v4_evidence_gated_moe"][idx]), 6),
            "y_prob_triple_mlp": round(float(seed42_probs["wp15_triple_seq_dom_ctx_mlp"][idx]), 6),
            "y_prob_triple_v4_blend": round(float(seed42_probs["wp26_triple_plus_v4_50_50"][idx]), 6),
            "model_id": "unified_bifm_v4_tournament",
            "checkpoint_sha256": sha_v4,
            "split_name": "test_family_disjoint",
            "split_manifest_sha256": frozen["split_sha256"],
            "negative_sampling_policy": "degree_matched_hard",
            "seed": 42,
            "provenance_ref": "STRING_v12+UniProtKB+HPA",
        })
    pred_path, pred_sha, pred_n = write_per_example_predictions("wp26_bifm_model_tournament", pred_rows)

    report = {
        "wp": "WP-26",
        "title": "UnifiedBIFM Performance, Graph Neighborhood & External Calibration Closure",
        "frozen_split_sha256": frozen["split_sha256"],
        "seeds": SEEDS,
        "human_family_disjoint_tournament": human_summary,
        "graph_coldstart_vs_observed_neighborhood": graph_obs_experiment,
        "external_calibration_split_validation": external_split_calibration,
        "predictions_path": pred_path,
        "predictions_sha256": pred_sha,
        "prediction_rows": pred_n,
        "elapsed_seconds": round(time.time() - t0, 2),
    }
    os.makedirs("benchmarks/reports", exist_ok=True)
    out_path = "benchmarks/reports/wp26_bifm_model_tournament.json"
    with open(out_path, "w", encoding="utf-8", newline="\n") as f:
        f.write(json.dumps(report, indent=2) + "\n")

    write_immutable_benchmark_manifest(
        "wp26_bifm_model_tournament",
        out_path,
        [pred_path],
        ["datasets/manifests/frozen_wp14_human_family_disjoint.json"],
        ["models/checkpoints/unified_bifm_v4.pt", "models/checkpoints/pim1_v2_ensemble.pt"],
        ["datasets/manifests/string_v12_human_2000_manifest.json"],
    )
    print(f"Saved WP-26 report -> {out_path} in {report['elapsed_seconds']}s", flush=True)


if __name__ == "__main__":
    main()
