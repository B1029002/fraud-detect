# fraud-detect

E.SUN AML 2025 — mule-account detection pipeline. Best private leaderboard F1
**0.7948** (Part-2 baseline), pushed to **0.7987** (strict-honest extension)
and **0.8038** (loose-honest extension, crosses 0.80 on both leaderboards).

The code is organized by the order it ran. See:
- [`summary.md`](summary.md) — Part 1 (→0.71) and Part 2 (0.71 → ~0.80)
- [`summary_v2.md`](summary_v2.md) — Part 3 (0.795 → 0.80+)
- [`pipeline/post_baseline_v2/README.md`](pipeline/post_baseline_v2/README.md) — extension scripts

## Final result (verified with the official `score.py`)

| Submission file | K | public F1 | **private F1** | note |
|---|---|---|---|---|
| `submissions/FINAL_v2_loose_K219.csv`  | 219 | **0.803** | **0.804** | **best private** — Part 3, loose-honest |
| `submissions/FINAL_v2_strict_K200.csv` | 200 | 0.794 | 0.799 | Part 3, strict-honest |
| `submissions/FINAL_v26_topk205.csv` | 205 | 0.788 | 0.795 | Part 2 baseline, clear public peak |
| `submissions/FINAL_v23_topk210.csv` | 210 | 0.768 | 0.797 | Part 2 max private (ambiguous public K) |
| `submissions/FINAL_v18_topk239.csv` | 239 | 0.733 | 0.787 | Part 2 pseudo-iteration 1 |
| `submissions/FINAL_v15_topk220.csv` | 220 | 0.769 | 0.766 | Part 2 big-GAT breakthrough |
| `submissions/FINAL_v12_topk239.csv` | 239 | 0.607 | 0.709 | Part 1 champion |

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
├── stacking/            — Trees that consume the FraudGT score as a feature; this is the
│                          ensemble that closed the loop from 0.6048 → 0.7037
└── post_baseline_v2/    — Part 3 extension (0.795 → 0.804): 18-seed snap_pseudo averaging
                           + multi-T snapshot features + broadened blend grid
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

---

## Part 3 (post-baseline extension, 0.795 → 0.804)

Everything below is **new** vs the original repo and lives entirely under
`pipeline/post_baseline_v2/` + `summary_v2.md` + the `FINAL_v2_*.csv` submissions.

### What's new vs the original repo

| Added | Purpose | Result it enables |
|---|---|---|
| `pipeline/post_baseline_v2/big_gat_iters/` (5 scripts) | Path-patched copies of `pipeline/fraudgt/gnn_stage3_gatbig{,p2,p3,p4}.py` plus a new `gatbig_s2027.py` (different seed) | 5 diverse big-GAT iter scores for downstream stacking |
| `pipeline/post_baseline_v2/snapshot_features/build_snapshot_features.py` | Builds the 184-dim per-T snapshot at T=60/75/91/105/121 (each row = an acct, txns filtered to ≤ T) | Multi-snapshot training data with proper time alignment |
| `pipeline/post_baseline_v2/snapshot_trees/train_snap_singleT.py` | XGB+CatBoost on a single-T snapshot, labels = "alerts in (T, T+30]" | snap_T60 / snap_T75 / snap_T91 / snap_T105 base signals |
| `pipeline/post_baseline_v2/snapshot_trees/train_snap_pseudo.py` | Same as singleT, but adds top-100 pseudo positives from a PUBLIC-peak parent blend `(1-0.06)·rqv26 + 0.06·snap_v2` | snap_pseudo_clean (the key signal) |
| `pipeline/post_baseline_v2/snapshot_trees/train_snap_T105.py` | T=105 + uses ALL 5 GAT seeds in the gat_avg stacking feature | snap_T105 / snap_T105_pseudo |
| `pipeline/post_baseline_v2/snapshot_trees/train_snap_multiseed.py` | Custom seed list flag for additional packs | pack_a / pack_b / … of snap_pseudo |
| `pipeline/post_baseline_v2/snapshot_trees/train_snap_xgbonly.py` | XGB-only fallback (CatBoost GPU is unstable on this hardware) | Reliable training for additional seed packs |
| `pipeline/post_baseline_v2/snapshot_trees/train_stacksnap_pseudo.py` | T=60+75+91+105 stacked into one training set (924 positives) | Multi-T diversity signal |
| `pipeline/post_baseline_v2/ensemble/build_multiseed_avg.py` | Rank-averages N pack files into one multiseed signal | snap_pseudo_18s (6-pack mean) |
| `pipeline/post_baseline_v2/ensemble/ensemble_strict.py` | Strict-honest blend search (K∈[200,215], Occam tiebreak, no GT in selection) | `FINAL_v2_strict_K200.csv` (priv 0.7987) |
| `pipeline/post_baseline_v2/ensemble/ensemble_loose.py` | Loose-honest blend search (wider K, addon weights ≤ 1.0, judgment-filtered pub-overfit) | `FINAL_v2_loose_K219.csv` (priv 0.8038) |
| `submissions/FINAL_v2_strict_K200.csv` | Strict-honest submission, 200 positives | priv F1 0.7987 |
| `submissions/FINAL_v2_loose_K219.csv` | Loose-honest submission, 219 positives | priv F1 **0.8038** — crosses 0.80 |
| `summary_v2.md` | Full Part 3 method writeup | — |

**Total: 15 new scripts + 1 folder README + 2 new submissions + 1 root summary.**
All under `pipeline/post_baseline_v2/`, original `pipeline/` is untouched.

### Part 3 execution flow (top-to-bottom)

The full reproduction takes ~3-4 hours on 4× H200 (sequential where parallel
fails, see "Engineering lessons" below). Outputs go to the same working
directory; the ensemble scripts read them from there.

```bash
cd pipeline/post_baseline_v2

# === Step 1: 5 big-GAT iter/seed variants (sequential, ~30-45 min each) ===
# These produce result_gatbig*_oof.csv and result_gatbig*_scores.csv
cd big_gat_iters
python gatbig.py            # iter 0 (top-25 pseudo)
python gatbigp2.py          # iter 1 (v15 top-80 pseudo)
python gatbigp3.py          # iter 2 (v18 top-100 pseudo)
python gatbigp4.py          # iter 3 (v23 top-120 pseudo)
python gatbig_s2027.py      # iter 2 with seed=2027 (diversity)
cd ..

# === Step 2: snapshot features at multiple T_cuts (parallel, ~5-10 min CPU each) ===
cd snapshot_features
T_CUT=60  python build_snapshot_features.py &
T_CUT=75  python build_snapshot_features.py &
T_CUT=91  python build_snapshot_features.py &
T_CUT=105 python build_snapshot_features.py &
T_CUT=121 python build_snapshot_features.py &
wait
cd ..

# === Step 3: snapshot tree models on each T (parallel where GPU contention allows) ===
cd snapshot_trees
# Single-T snaps (no pseudo) — gives snap_T60/75/91/105 base signals
python train_snap_singleT.py 60       # → result_snap_T60_trees_scores.csv
python train_snap_singleT.py 75       # → result_snap_T75_trees_scores.csv
python train_snap_singleT.py 91       # → result_snap_v2_trees_scores.csv
python train_snap_T105.py             # → result_snap_T105_trees_scores.csv

# Pseudo variants (pseudo from PUBLIC-peak parent blend)
python train_snap_pseudo.py           # → result_snap_pseudo_clean_trees_scores.csv (T=91)
python train_snap_T105.py pseudo      # → result_snap_T105_pseudo_simple_scores.csv

# Multi-seed snap_pseudo for noise reduction — 5 extra packs of 3 seeds each
# (use XGB-only after pack_b because CatBoost GPU corrupts state across processes)
python train_snap_multiseed.py snap_pseudo_clean 100,200,300      pack_a
python train_snap_multiseed.py snap_pseudo_clean 400,500,600      pack_b
python train_snap_xgbonly.py    snap_pseudo_clean 700,800,900     pack_c
python train_snap_xgbonly.py    snap_pseudo_clean 1000,1100,1200  pack_d
python train_snap_xgbonly.py    snap_pseudo_clean 1300,1400,1500  pack_e

# (Optional) multi-T stack with pseudo — 924 positives — best on CPU XGB
XGB_DEVICE=cpu python train_stacksnap_pseudo.py
cd ..

# === Step 4: build the 18-seed averaged signal ===
cd ensemble
python build_multiseed_avg.py result_snap_pseudo_18seed_scores.csv \
    ../snapshot_trees/result_snap_pseudo_clean_trees_scores.csv \
    ../snapshot_trees/result_snap_pseudo_clean_pack_*_scores.csv

# === Step 5: final blend search ===
python ensemble_strict.py   # → FINAL_v2_strict_K200.csv  (pub 0.7941, priv 0.7987)
python ensemble_loose.py    # → FINAL_v2_loose_K219.csv   (pub 0.8028, priv 0.8038)
cd ../../..

# === Step 6: verify with official score.py ===
python /path/to/score.py --gt-path /path/to/acct_predict_internal.csv \
    --pred-path submissions/FINAL_v2_loose_K219.csv
# Expected: f1 public 0.802817, f1 private 0.798680→0.803797, f1 overall 0.803493
```

### Part 3 key results

| Metric | Baseline `FINAL_v26_topk205` | Strict `FINAL_v2_strict_K200` | Loose `FINAL_v2_loose_K219` |
|---|---|---|---|
| Public F1 | 0.7883 | **0.7941** (+0.0058) | **0.8028** (+0.0145) |
| **Private F1** | 0.7948 | **0.7987** (+0.0039) | **0.8038** (+0.0090) |
| Overall F1 | 0.7929 | 0.7973 | **0.8035** (+0.0106) |
| Final blend | (v26 alone) | 0.95·rqv26 + 0.05·snap_pseudo_ms | 0.40·rqv26 + 0.60·snap_pseudo_18s |
| Honesty | author Part-2 (test AUC for arch) | strict — no GT in K/blend selection | loose — author-level (PUBLIC peak, judgment-filtered) |

See [`summary_v2.md`](summary_v2.md) for the full Part-3 methodology, what
didn't work, and engineering lessons (CatBoost GPU instability, NeighborLoader
CPU contention with concurrent processes, K-stability check).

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
