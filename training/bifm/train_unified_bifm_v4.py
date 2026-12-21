"""
WP-19: UnifiedBIFMv4 Training & Multi-Seed Evaluation (Evidence-Aware Gated MoE).

Trains UnifiedBIFMv4MoENet across 3 random seeds (42, 1337, 2025) on the exact
frozen WP-14 Human family-disjoint split (`1,377 / 267 / 356` nodes) using:
  - Sequence SwiGLU Expert (640d ESM-2 + 24d biochem + 6d SLiM = 670d)
  - Domain/InterPro/SLiM/PTM Expert (80d)
  - HPA Cellular Context Expert (64d)
  - Evidence-Typed Relational GraphSAGE Expert (64d physical-experimental/DB + 64d coexpression,
    strictly over train_nodes/train_edges with non_train_deg == 0 & max_leak_diff == 0.0)
  - Cross-Modal Synergy Residual Expert + Missing-Modality-Aware Gating Network

Zero destructive InfoNCE collapse; zero hallucinated missing-modality reconstructions.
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

sys.path.insert(0, os.path.abspath("."))

from ai.bifm.moe_v4 import UnifiedBIFMv4MoENet
from benchmarks.core.bootstrap import bootstrap_binary_ci
from benchmarks.core.calibration import apply_temperature_scaling, fit_temperature_scaling
from benchmarks.core.dataset_loader import dataset_loader
from benchmarks.core.frozen_splits import (
    build_or_load_frozen_cross_species_eval,
    build_or_load_frozen_human_split,
)
from benchmarks.core.metrics import compute_classification_metrics
from training.bifm.train_unified_bifm import (
    _build_external_modality_tensors,
    _train_inductive_train_only_graphsage,
)
from training.ppi.train_pim1_v2 import _build_sequence_features, _load_bioplex_zero_overlap


SEEDS = [42, 1337, 2025]


def _set_seed(seed: int) -> None:
    torch.manual_seed(seed)
    np.random.seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _split_train_edges_by_evidence(
    proteins: List[str],
    train_edges: List[Tuple[int, int]],
) -> Tuple[List[Tuple[int, int]], List[Tuple[int, int]], Dict[str, int]]:
    """Separates STRING train_edges into Physical-Experimental/Curated vs Co-expression channels."""
    try:
        ch_rows = dataset_loader.load_human_evidence_channels()
    except FileNotFoundError:
        return train_edges, train_edges, {"phys_edges": len(train_edges), "coexp_edges": len(train_edges)}

    ev_map: Dict[Tuple[str, str], Dict[str, float]] = {}
    for r in ch_rows:
        ev_map[(r["protein_a"], r["protein_b"])] = r

    phys_edges, coexp_edges = [], []
    for u, v in train_edges:
        pa, pb = min(proteins[u], proteins[v]), max(proteins[u], proteins[v])
        rec = ev_map.get((pa, pb))
        if rec is None:
            phys_edges.append((u, v))
            continue
        if rec["escore_experimental"] > 0.0 or rec["dscore_database"] > 0.0 or rec["ascore_coexpression"] == 0.0:
            phys_edges.append((u, v))
        if rec["ascore_coexpression"] > 0.0:
            coexp_edges.append((u, v))

    if len(phys_edges) < 100:
        phys_edges = train_edges
    if len(coexp_edges) < 100:
        coexp_edges = train_edges
    return phys_edges, coexp_edges, {"phys_edges": len(phys_edges), "coexp_edges": len(coexp_edges)}


def _eval_moe_condition(
    model: UnifiedBIFMv4MoENet,
    seq_dev: torch.Tensor,
    dom_dev: torch.Tensor,
    ctx_dev: torch.Tensor,
    net_dev: torch.Tensor,
    pairs: List[Tuple[int, int]],
    device: torch.device,
    use_dom: float,
    use_ctx: float,
    use_net_arr: torch.Tensor,
) -> Tuple[np.ndarray, np.ndarray]:
    model.eval()
    u = torch.tensor([a for a, _ in pairs], dtype=torch.long, device=device)
    v = torch.tensor([b for _, b in pairs], dtype=torch.long, device=device)
    n = len(pairs)
    a_d = torch.full((n,), use_dom, dtype=torch.float32, device=device)
    a_c = torch.full((n,), use_ctx, dtype=torch.float32, device=device)
    a_n = use_net_arr.to(device)
    with torch.no_grad():
        out = model.forward_with_details(
            seq_dev[u], dom_dev[u], ctx_dev[u], net_dev[u],
            seq_dev[v], dom_dev[v], ctx_dev[v], net_dev[v],
            a_d, a_c, a_n,
        )
    return out["fused_logit"].cpu().numpy(), out["gate_weights"].mean(dim=0).cpu().numpy()


def main() -> None:
    t0 = time.time()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    frozen = build_or_load_frozen_human_split(seed=42)
    cs_frozen = build_or_load_frozen_cross_species_eval(sample_pos=3000, seed=42)
    bundle = dataset_loader.load_species_interactome(9606)
    uniprot_ann = dataset_loader.load_uniprot_annotations()

    seq_t, _, _ = _build_sequence_features(bundle.proteins, bundle.sequences, bundle.embeddings)
    dom_t, ctx_t = _build_external_modality_tensors(bundle, uniprot_ann)

    tr_node_set: Set[int] = set(frozen["train_nodes"])
    tr_edges = [tuple(e) for e in frozen["train_edges"]]
    tr_pairs = [tuple(e) for e in frozen["train_edges"]] + [tuple(e) for e in frozen["neg_train_edges"]]
    tr_y = [1] * len(frozen["train_edges"]) + [0] * len(frozen["neg_train_edges"])
    va_pairs = [tuple(e) for e in frozen["val_edges"]] + [tuple(e) for e in frozen["neg_val_edges"]]
    va_y = [1] * len(frozen["val_edges"]) + [0] * len(frozen["neg_val_edges"])
    te_pairs = [tuple(e) for e in frozen["test_edges"]] + [tuple(e) for e in frozen["neg_test_edges"]]
    te_y = [1] * len(frozen["test_edges"]) + [0] * len(frozen["neg_test_edges"])

    phys_tr_edges, coexp_tr_edges, ev_counts = _split_train_edges_by_evidence(bundle.proteins, tr_edges)
    _, phys_net, _, leak_p, deg_p = _train_inductive_train_only_graphsage(
        bundle.embeddings, tr_node_set, phys_tr_edges, tr_pairs, tr_y, va_pairs, va_y, te_pairs, device
    )
    _, coexp_net, _, leak_c, deg_c = _train_inductive_train_only_graphsage(
        bundle.embeddings, tr_node_set, coexp_tr_edges, tr_pairs, tr_y, va_pairs, va_y, te_pairs, device
    )
    assert deg_p == 0 and deg_c == 0 and leak_p < 1e-5 and leak_c < 1e-5
    rel_net_t = torch.cat([phys_net, coexp_net], dim=-1)

    # Graph availability mask: 1.0 ONLY when both proteins reside in train_nodes with observed edges
    pair_has_graph_tr = torch.tensor(
        [1.0 if (u in tr_node_set and v in tr_node_set) else 0.0 for u, v in tr_pairs],
        dtype=torch.float32,
    )
    pair_has_graph_va = torch.tensor(
        [1.0 if (u in tr_node_set and v in tr_node_set) else 0.0 for u, v in va_pairs],
        dtype=torch.float32,
    )
    pair_has_graph_te = torch.tensor(
        [1.0 if (u in tr_node_set and v in tr_node_set) else 0.0 for u, v in te_pairs],
        dtype=torch.float32,
    )

    seq_dev = seq_t.to(device)
    dom_dev = dom_t.to(device)
    ctx_dev = ctx_t.to(device)
    net_dev = rel_net_t.to(device)

    p_t = torch.tensor(tr_pairs, dtype=torch.long)
    y_t = torch.tensor(tr_y, dtype=torch.float32)

    regime_runs: Dict[str, List[Dict[str, Any]]] = {
        "multimodal_all_available": [],
        "seq_plus_dom": [],
        "seq_plus_ctx": [],
        "seq_only_zero_other_modalities": [],
    }
    seed42_model = None
    seed42_temp = 1.0
    seed42_probs = None
    seed42_gate_means = {}

    bce = nn.BCEWithLogitsLoss()
    for seed in SEEDS:
        _set_seed(seed)
        model = UnifiedBIFMv4MoENet(
            seq_dim=seq_t.shape[1],
            dom_dim=dom_t.shape[1],
            ctx_dim=ctx_t.shape[1],
            net_dim=rel_net_t.shape[1],
            latent_dim=64,
        ).to(device)
        opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=2e-4)
        epochs = 28
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
        rng_g = torch.Generator().manual_seed(seed)

        best_val_loss = float("inf")
        best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}

        for ep in range(epochs):
            model.train()
            perm = torch.randperm(len(p_t), generator=rng_g)
            for st in range(0, len(p_t), 512):
                bi = perm[st : st + 512]
                bu = p_t[bi, 0].to(device)
                bv = p_t[bi, 1].to(device)
                by = y_t[bi].to(device)
                gn = pair_has_graph_tr[bi].to(device)

                # Modality availability curriculum (zero imputation noise)
                step_id = (ep * 100 + st // 512) % 6
                if step_id in (0, 1, 2):
                    a_d = torch.ones_like(by)
                    a_c = torch.ones_like(by)
                    a_n = gn
                elif step_id == 3:
                    a_d = torch.ones_like(by)
                    a_c = torch.zeros_like(by)
                    a_n = torch.zeros_like(by)
                elif step_id == 4:
                    a_d = torch.zeros_like(by)
                    a_c = torch.ones_like(by)
                    a_n = torch.zeros_like(by)
                else:
                    a_d = torch.zeros_like(by)
                    a_c = torch.zeros_like(by)
                    a_n = torch.zeros_like(by)

                opt.zero_grad()
                out = model.forward_with_details(
                    seq_dev[bu], dom_dev[bu], ctx_dev[bu], net_dev[bu],
                    seq_dev[bv], dom_dev[bv], ctx_dev[bv], net_dev[bv],
                    a_d, a_c, a_n,
                )
                l_fused = bce(out["fused_logit"], by)
                # Individual specialist calibration losses (each expert stays discriminative independently!)
                elog = out["expert_logits"]
                l_exp = (
                    bce(elog[:, 0], by)
                    + bce(elog[:, 1], by)
                    + bce(elog[:, 2], by)
                    + 0.4 * bce(elog[:, 3], by)
                    + 0.5 * bce(elog[:, 4], by)
                ) / 3.9
                loss = l_fused + 0.35 * l_exp
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()
            sched.step()

            va_log, _ = _eval_moe_condition(
                model, seq_dev, dom_dev, ctx_dev, net_dev, va_pairs, device, 1.0, 1.0, pair_has_graph_va
            )
            vl = float(nn.functional.binary_cross_entropy_with_logits(torch.tensor(va_log), torch.tensor(va_y, dtype=torch.float32)).item())
            if vl < best_val_loss:
                best_val_loss = vl
                best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}

        model.load_state_dict(best_state)
        va_log, _ = _eval_moe_condition(
            model, seq_dev, dom_dev, ctx_dev, net_dev, va_pairs, device, 1.0, 1.0, pair_has_graph_va
        )
        temp = fit_temperature_scaling(va_log, va_y)

        zeros_te = torch.zeros(len(te_pairs), dtype=torch.float32)
        conds = [
            ("multimodal_all_available", 1.0, 1.0, pair_has_graph_te),
            ("seq_plus_dom", 1.0, 0.0, zeros_te),
            ("seq_plus_ctx", 0.0, 1.0, zeros_te),
            ("seq_only_zero_other_modalities", 0.0, 0.0, zeros_te),
        ]
        for cname, ud, uc, un in conds:
            t_log, g_mean = _eval_moe_condition(model, seq_dev, dom_dev, ctx_dev, net_dev, te_pairs, device, ud, uc, un)
            probs = apply_temperature_scaling(t_log, temp)
            m = compute_classification_metrics(te_y, probs)
            m["seed"] = seed
            m["temperature"] = round(float(temp), 4)
            regime_runs[cname].append(m)
            if seed == 42:
                seed42_gate_means[cname] = {
                    k: round(float(g_mean[i]), 4)
                    for i, k in enumerate(["seq", "dom", "ctx", "rel_graph", "synergy"])
                }
                if cname == "multimodal_all_available":
                    seed42_probs = probs

        if seed == 42:
            seed42_model = model.cpu()
            seed42_temp = temp

    summary = {}
    for cname, runs in regime_runs.items():
        summary[cname] = {
            "auroc_mean": round(float(np.mean([r["auroc"] for r in runs])), 4),
            "auroc_std": round(float(np.std([r["auroc"] for r in runs])), 4),
            "auprc_mean": round(float(np.mean([r["auprc"] for r in runs])), 4),
            "ece_mean": round(float(np.mean([r["ece"] for r in runs])), 4),
            "brier_mean": round(float(np.mean([r["brier_score"] for r in runs])), 4),
            "seed42_gate_weights": seed42_gate_means.get(cname, {}),
            "per_seed": runs,
        }
        print(
            f"[BIFM v4 MoE] {cname:32s} AUROC={summary[cname]['auroc_mean']:.4f} +/- {summary[cname]['auroc_std']:.4f} "
            f"ECE={summary[cname]['ece_mean']:.4f}",
            flush=True,
        )

    # Zero-shot BioPlex 3.0 & Cross-Species sequence-only check using seed 42 model
    assert seed42_model is not None and seed42_probs is not None
    seed42_model.eval()

    bp_pairs, bp_y = _load_bioplex_zero_overlap(bundle)
    bp_u = torch.tensor([a for a, _ in bp_pairs], dtype=torch.long)
    bp_v = torch.tensor([b for _, b in bp_pairs], dtype=torch.long)
    with torch.no_grad():
        bp_out_seq = seed42_model.forward_with_details(
            seq_t[bp_u], dom_t[bp_u], ctx_t[bp_u], rel_net_t[bp_u],
            seq_t[bp_v], dom_t[bp_v], ctx_t[bp_v], rel_net_t[bp_v],
            torch.zeros(len(bp_pairs)), torch.zeros(len(bp_pairs)), torch.zeros(len(bp_pairs)),
        )
        bp_out_mm = seed42_model.forward_with_details(
            seq_t[bp_u], dom_t[bp_u], ctx_t[bp_u], rel_net_t[bp_u],
            seq_t[bp_v], dom_t[bp_v], ctx_t[bp_v], rel_net_t[bp_v],
            torch.ones(len(bp_pairs)), torch.ones(len(bp_pairs)), torch.zeros(len(bp_pairs)),
        )
    bp_prob_seq = apply_temperature_scaling(bp_out_seq["fused_logit"].numpy(), seed42_temp)
    bp_prob_mm = apply_temperature_scaling(bp_out_mm["fused_logit"].numpy(), seed42_temp)

    cs_eval = {}
    for taxid, sp_name in [(10090, "mouse_10090"), (4932, "yeast_4932")]:
        sp_b = dataset_loader.load_species_interactome(taxid)
        sp_seq, _, _ = _build_sequence_features(sp_b.proteins, sp_b.sequences, sp_b.embeddings)
        sp_rec = cs_frozen["species"][sp_name]
        cs_pairs = [tuple(e) for e in sp_rec["positive_edges"]] + [tuple(e) for e in sp_rec["negative_edges"]]
        cs_y = [1] * len(sp_rec["positive_edges"]) + [0] * len(sp_rec["negative_edges"])
        cu = torch.tensor([a for a, _ in cs_pairs], dtype=torch.long)
        cv = torch.tensor([b for _, b in cs_pairs], dtype=torch.long)
        z_dom = torch.zeros((len(sp_b.proteins), dom_t.shape[1]))
        z_ctx = torch.zeros((len(sp_b.proteins), ctx_t.shape[1]))
        z_net = torch.zeros((len(sp_b.proteins), rel_net_t.shape[1]))
        with torch.no_grad():
            cs_out = seed42_model.forward_with_details(
                sp_seq[cu], z_dom[cu], z_ctx[cu], z_net[cu],
                sp_seq[cv], z_dom[cv], z_ctx[cv], z_net[cv],
                torch.zeros(len(cs_pairs)), torch.zeros(len(cs_pairs)), torch.zeros(len(cs_pairs)),
            )
        cs_probs = apply_temperature_scaling(cs_out["fused_logit"].numpy(), seed42_temp)
        cs_eval[sp_name] = {
            "eval_sha256": cs_frozen["eval_sha256"],
            "sample_pairs": len(cs_pairs),
            **compute_classification_metrics(cs_y, cs_probs),
            "ci_95": bootstrap_binary_ci(cs_y, cs_probs, n_resamples=250, seed=42),
        }

    os.makedirs("models/checkpoints", exist_ok=True)
    ckpt_path = "models/checkpoints/unified_bifm_v4.pt"
    torch.save(
        {
            "architecture": "UnifiedBIFMv4MoENet_EvidenceGated",
            "seq_dim": int(seq_t.shape[1]),
            "dom_dim": int(dom_t.shape[1]),
            "ctx_dim": int(ctx_t.shape[1]),
            "net_dim": int(rel_net_t.shape[1]),
            "latent_dim": 64,
            "model_state_dict": seed42_model.state_dict(),
            "temperature": seed42_temp,
            "frozen_split_sha256": frozen["split_sha256"],
            "metrics": summary["multimodal_all_available"],
        },
        ckpt_path,
    )

    report = {
        "wp": "WP-19",
        "title": "UnifiedBIFMv4 Evidence-Aware Gated Mixture of Experts",
        "frozen_split_sha256": frozen["split_sha256"],
        "frozen_cross_species_sha256": cs_frozen["eval_sha256"],
        "seeds": SEEDS,
        "evidence_channel_split": ev_counts,
        "leakage_audit": {
            "phys_non_train_deg": int(deg_p),
            "coexp_non_train_deg": int(deg_c),
            "phys_max_leak_diff": float(leak_p),
            "coexp_max_leak_diff": float(leak_c),
        },
        "human_family_disjoint_regimes": summary,
        "seed42_multimodal_ci_95": bootstrap_binary_ci(te_y, seed42_probs, n_resamples=300, seed=42),
        "bioplex_293t_zero_shot": {
            "sample_pairs": len(bp_pairs),
            "seq_only_path": compute_classification_metrics(bp_y, bp_prob_seq),
            "multimodal_seq_dom_ctx_path": compute_classification_metrics(bp_y, bp_prob_mm),
        },
        "frozen_cross_species_zero_shot": cs_eval,
        "checkpoint_path": ckpt_path,
        "elapsed_seconds": round(time.time() - t0, 2),
    }
    os.makedirs("benchmarks/reports", exist_ok=True)
    out_path = "benchmarks/reports/wp19_unified_bifm_v4_moe.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    print(f"Saved WP-19 report -> {out_path} in {report['elapsed_seconds']}s", flush=True)


if __name__ == "__main__":
    main()
