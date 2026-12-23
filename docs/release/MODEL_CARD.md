# PROTEA Model Card Collection (`protea-v2.0.0-l2-rc1`)

**Registry Source:** [`models/registry.json`](../../models/registry.json) & [`ai/bifm/canonical_registry.py`](../../ai/bifm/canonical_registry.py)  
**All Models Maturity Status:** Provisional **`L2`** (`release_approved = false`)

PROTEA deliberately separates specialized prediction heads from the multimodal `UnifiedBIFM` family so no model is presented as universally dominant across sequence, affinity, docking, context, and cross-species tasks.

---

## 1. Unified Multimodal Models (`UnifiedBIFM`)

### `unified_bifm_v4` (`4.0.0`) — Evidence-Gated MoE

- **Architecture:** `UnifiedBIFMv4MoENet_EvidenceGated` (`seq 670d + domain 80d + HPA context 64d + train-only relational GraphSAGE 128d -> evidence-gated synergy MoE`).
- **Checkpoint SHA-256:** `3ecde0ed2341...` (`models/checkpoints/unified_bifm_v4.pt`)
- **Provenance Class:** `reproducible_with_limitations` (pre-WP33 trained checkpoint reconstructed into `models/provenance/runs/`).
- **Verified Benchmarks (`WP-19` / `WP-20` / `WP-34`):**
  - Human WP-14 family-disjoint (3-seed mean, `WP-34.4`): AUROC `0.8747 +/- 0.0056`, AUPRC `0.8871`, ECE `0.0290` (`0.8792` in initial WP-19 training card).
  - Cross-species sequence-only (`WP-34.3`): Mouse `0.8738` full / `0.8441` strict remote; Yeast `0.7422` full / `0.7323` strict remote; Fly `0.9174` full / `0.7995` strict remote.
  - External BioPlex 293T zero-shot (`WP-20`): `0.6379` multimodal (`0.6256` seq-only, uncalibrated ECE `0.1975`).
- **Limitations:** Relational graph expert receives `0.0` weight for cold-start proteins lacking training neighbors; trails `val_tuned_specialist_stack` (`0.9093`) and `SimpleConcatMLP` (`0.8906`) on in-domain Human family-disjoint PPI; requires assay recalibration for BioPlex AP-MS.

### `unified_bifm_v3` (`3.0.0`) & `unified_bifm_v1` (`2.0.0`)

- **Checkpoints:** `651ab0af5213...` (`unified_bifm_v3.pt`), `365827afba2f...` (`unified_bifm_v1.pt`).
- **Role:** Historical leakage-free baselines retained for ablation & provenance regression comparison (`v3` Human multimodal `0.7857`, Mouse `0.7844`, BioPlex 293T `0.5919`). Superseded by `unified_bifm_v4` and specialist blends.

---

## 2. Specialist Models (Separated by Domain & Task)

| Model ID               | Domain / Task                                | Architecture                                            | Checkpoint SHA-256 Prefix | Verified Task Metrics                                                                 | Primary Limitations                                                                   |
| :--------------------- | :------------------------------------------- | :------------------------------------------------------ | :------------------------ | :------------------------------------------------------------------------------------ | :------------------------------------------------------------------------------------ |
| `pim1_v2_ensemble`     | Sequence-only binary PPI                     | Bilinear SwiGLU + CrossAttn + XGBoost Meta (`670d`)     | `2e889de28be8`            | Human family-disjoint `0.8216` (3-seed mean); SwiGLU `0.7715` (`ECE 0.0305` in WP-34) | Blind to tissue/subcellular context and PTMs.                                         |
| `pim1_siamese_esm2_v1` | Sequence-only binary PPI (Siamese ESM-2)     | `SiamesePairESM2` (`640 -> 256 -> 128`)                 | `482feaccb3fa`            | Human `0.8412`; strict remote Mouse `0.8658`, Yeast `0.7333`, Fly `0.8545`            | Uncalibrated probabilities across species (`ECE 0.1575` Mouse strict); zero context.  |
| `pim1_cross_attn_v1`   | Sequence-only binary PPI (Cross-Attention)   | `CrossAttentionPairNet`                                 | `b81a188701fa`            | Human family-disjoint `0.8180`                                                        | Higher parameter variance than Siamese baseline.                                      |
| `graphsage_string_v1`  | Transductive/Inductive Human STRING subgraph | `GatedDualSAGE` (2-layer SAGEConv + ESM-2 gate)         | `a11b1ee3e4a2`            | Transductive random edge split `0.9854`; cold-start inductive `0.7010`                | In-graph topology inflates transductive AUROC (`0.9854` -> `0.7010` cold-start drop). |
| `pim5_affinity_v1`     | Protein complex binding `DeltaG_mut`         | `PIM5AffinityNet` (SKEMPI 2.0 interface biophysics)     | `dc6c58cf35fc`            | PDB-disjoint Pearson `r = 0.5692`                                                     | Assay heterogeneity (SPR/ITC); binary PPI probabilities cannot replace `Kd`.          |
| `pim7_rewiring_v1`     | Mutation `DeltaDeltaG` & network rewiring    | `PIM7MutationRewiringNet`                               | `20068a1645f7`            | PDB-disjoint Pearson `r = 0.5175`                                                     | Under-predicts rare stabilizing mutations; no explicit rotamer repacking.             |
| `saii_v2_egnn`         | Structural interface DockQ decoy rescoring   | `InterfaceEGNNDockQScorer_SE3Invariant` (`SE(3)` exact) | `575b3c06aee3`            | WP-18 held-out Spearman `0.4683`, Top-5 DockQ `0.6893`; WP-27 blind Top-1 `0.0160`    | Valid for decoy rescoring only; NOT competitive as a blind global docking solver.     |
| `caie_context_mlp_v2`  | Tissue & subcellular-conditioned PPI         | `ContextConditionedInteractionMLP` (HPA + STRING)       | `1cfb65bdfe1f`            | Protein-disjoint `0.7429`, held-out tissue `0.7521`                                   | RNA tissue nTPM only approximates active protein complex stoichiometry.               |
| `sbi_temporal_v1`      | Deterministic MAPK ODE surrogate             | `TemporalStateTransitionNet`                            | `c053163d9146`            | `BIOMD10` held-out simulated trajectory `R2 = 0.8599`                                 | Trained on simulated deterministic MAPK kinetics; not fitted on experimental data.    |

---

## 3. Recommended Production Pattern (`val_tuned_specialist_stack`, WP-34.4)

Combining calibrated `SimpleConcatMLP` (`Seq+Dom+Ctx`), `unified_bifm_v4_moe`, and `pim1_v2_swiglu` via Logistic Regression stacked strictly on frozen `val_pairs` achieves **`0.9093 +/- 0.0001` AUROC** and **`0.0276` ECE** on the frozen Human WP-14 test set (`p_holm = 0.0198` vs each base learner via multiplicity-preserving protein-block bootstrap).
