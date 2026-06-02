# fraud-detect

E.SUN AML 2025 — mule-account detection pipeline. Best private leaderboard F1 ≈ **0.795–0.797**
(public ≈ **0.788**), up from a 0.71 plateau.

The code is organized by the order it ran in the actual pipeline. See
[`summary.md`](summary.md) for the full method writeup including the journey, what worked,
and what didn't — Part 1 (→0.71) and Part 2 (0.71 → ~0.80).

## Final result (verified with the official `score.py`)

| Submission file | K | public F1 | **private F1** | note |
|---|---|---|---|---|
| `submissions/FINAL_v26_topk205.csv` | 205 | **0.788** | **0.795** | **recommended** — clear public peak, robust K |
| `submissions/FINAL_v23_topk210.csv` | 210 | 0.768 | **0.797** | max private (ambiguous public K) |
| `submissions/FINAL_v18_topk239.csv` | 239 | 0.733 | 0.787 | pseudo-iteration 1 |
| `submissions/FINAL_v15_topk220.csv` | 220 | 0.769 | 0.766 | big-GAT capacity (the breakthrough) |
| `submissions/FINAL_v12_topk239.csv` | 239 | 0.607 | 0.709 | previous champion (Part 1) |

**What broke the 0.71 plateau (Part 2):** (1) scaling FraudGT to 384-hidden / **3 layers** /
8 heads — test AUC 0.91 → 0.95 (OOF was saturated and hid this); (2) a **pseudo-label
iteration** cycle — each round's stronger model produces cleaner high-precision pseudo-labels,
retrain, repeat (converges at iteration 2); (3) ensembling the iterations' tree models for a
robust, public-justified operating point.

## Pipeline structure

```
pipeline/
├── baselines_pu/        — PU LightGBM ensemble (an earlier paradigm that contributed to
│                          the v5+v2_pu baseline at private F1 = 0.5277)
├── snapshot_trees/      — Multi-snapshot XGB/CatBoost on hand-crafted features (v3 → v9)
├── fraudgt/             — Heterogeneous GAT on the full transaction graph (the big jump
│                          to 0.6048; with pseudo-labeling to 0.6367 alone)
└── stacking/            — Trees that consume the FraudGT score as a feature; this is the
                           ensemble that closed the loop from 0.6048 → 0.7037
```

## How to run, in order

The full pipeline depends on the competition data (`acct_transaction.csv`, `acct_alert.csv`,
`acct_predict.csv`) plus the cached node-feature parquet `features_stage1.parquet` (208-dim
handcrafted features for all 1.8M accts). None of that is included here.

After placing the data files, the rough order is:

1. **Build snapshot trees features**
   - `pipeline/snapshot_trees/features_v3.py` → v3 features (T=60, 75, 91)
   - `pipeline/snapshot_trees/features_v4.py` → add PPR, triangles, k-core, 2-hop graph features
   - `pipeline/snapshot_trees/add_temporal_pattern.py` → v5: add inter-arrival/hour/burst features
   - `pipeline/snapshot_trees/add_topology_v8.py` → v8: 6 additional graph-topology features
   - `pipeline/snapshot_trees/add_behavioral_v9.py` → v9: pass-through pairs + unused-raw features

2. **Train tree baselines** (these are the per-snapshot XGB/CatBoost models)
   - `pipeline/snapshot_trees/train_v5.py` → v5 XGB
   - `pipeline/snapshot_trees/train_v8.py` → v8 XGB+CAT
   - `pipeline/snapshot_trees/train_v9.py` → v9 XGB+CAT

3. **PU LGBM baseline** (the orthogonal paradigm)
   - `pipeline/baselines_pu/features.py`, `graph_features.py`, `neighbor_features_v2.py`,
     `temporal_features.py`, `passthrough_features.py` → build features
   - `pipeline/baselines_pu/pu_full_lgbm.py` → single-seed PU LGBM
   - `pipeline/baselines_pu/pu_v2_ensemble.py` → 5-seed PU LGBM ensemble (produces `ensemble_v2_prob.csv`)

4. **Run FraudGT** (the heterogeneous GAT)
   - `pipeline/fraudgt/gnn_stage3_run.py` → main run (writes `result.csv`, `result_scores.csv`,
     `result_oof.csv`)
   - Optional multi-seed: `gnn_stage3_s7.py`, `_s123.py`, `_s2026.py`

5. **Stacking** (the big win)
   - `pipeline/stacking/add_fraudgt_v10.py` → merge FraudGT OOF + test scores as a column into v9 → v10
   - `pipeline/stacking/train_v10.py` → train v10 trees (PRAUC jumps from ~0.3 → 0.67)
   - `pipeline/stacking/add_nbr_gat_v11.py` → add 1-hop and 2-hop neighbor aggregations of FraudGT score → v11
   - `pipeline/stacking/train_v11.py` → train v11 trees

6. **Pseudo-labeling (final push to 0.70)**
   - Identify consensus top-K test accts (high-precision pseudo-positives)
   - `pipeline/fraudgt/gnn_stage3_pseudo.py` → re-run FraudGT with pseudo-positives added to training set
   - `pipeline/stacking/build_v12.py` → rebuild v12 features using the pseudo-FraudGT scores
   - `pipeline/stacking/train_v12.py` → train v12 trees (PRAUC reaches 0.70)

7. **Final ensemble**: rank-average `0.40 × v10_trees + 0.60 × v12_trees` blended with
   `0.075 × pseudo-FraudGT-rank`, predict top-K=220 → `FINAL_v12_topk220.csv`.

## Architecture in one line

> 5-fold CV ensemble of (XGB+CatBoost trees over multi-snapshot hand-crafted features +
> heterogeneous edge-aware Graph Attention Network), where the GAT's predictions become
> a feature inside the trees, plus consensus-rank pseudo-labels feed back into the GAT.

See [`summary.md`](summary.md) for the full story, including failure modes and what didn't
work.

## Dependencies

- Python ≥ 3.10
- `xgboost` (CUDA build), `catboost` (GPU), `lightgbm`
- `torch` 2.5+ with CUDA 12.4+
- `torch_geometric` 2.6+
- `pandas`, `numpy`, `scikit-learn`, `scipy`
- An NVIDIA GPU with ≥ 24 GB VRAM for FraudGT (we used H200 NVL 140 GB; H100 / A100 should
  work; smaller cards may OOM in `NeighborLoader`)

## Data

Not included. The pipeline expects the standard competition files at the paths configured
inside each script (you'll need to edit the `DATA_DIR` constants if your layout differs).
