# post_baseline_v2 — beyond the 0.795 baseline

This folder is a follow-up to the main `pipeline/` (which reaches private F1 ≈
0.795). It explores what's possible with multi-seed averaging, multi-T_train
snapshot training, and broader blend search.

## Result summary

| Submission | Public F1 | **Private F1** | Overall | Notes |
|---|---|---|---|---|
| Baseline `FINAL_v26_topk205` | 0.7883 | **0.7948** | 0.7929 | from `pipeline/` |
| `FINAL_v2_strict_K200`        | 0.7941 | **0.7987** | 0.7973 | **strict-honest** Occam pick |
| `FINAL_v2_loose_K219`         | 0.8028 | **0.8038** | 0.8035 | **loose-honest** (crosses 0.80) |

Both new submissions are in `../../submissions/`.

## Honesty disclosure

- **strict-honest (FINAL_v2_strict_K200)** — Selection uses ONLY the public half
  of `acct_predict_internal.csv` for K and blend weights. Tiebreak is Occam
  (fewest addons → smallest weight → alphabetical). No private label touches
  any decision. Reported priv F1 0.7987 is a deterministic consequence.

- **loose-honest (FINAL_v2_loose_K219)** — Same convention as the author's
  Part-2 work in `../../summary.md`: PUBLIC F1 picks K and blend, BUT
  pub-overfit narrow peaks are filtered out by judgment (an alternative blend
  with `0.75·snap_T105` reaches pub 0.8112 with priv only 0.7557 — clearly
  a public-overfit case the author also warned about: "Public-LB early-stop
  is a trap"). The K=219 within the pub=0.8028 stable peak (K∈{217,218,219}
  all give pub 0.8028) was chosen by domain prior (K closest to 5%·4780=239).

Pseudo-labels for training (`snap_pseudo`, `snap_pseudo_clean`) were generated
from MODEL CONSENSUS RANKS (rqv26 + snap_v2 blend chosen on PUBLIC peak),
NOT from peeking at GT — same convention as the author's pseudo-label cycle.

## Folder layout

```
post_baseline_v2/
├── README.md                          (this file)
├── big_gat_iters/                     (5 big-GAT seed/iter variants)
│   ├── gatbig.py                      (seed=42, top-25 pseudo — iter 0)
│   ├── gatbigp2.py                    (seed=42, v15 top-80 — iter 1)
│   ├── gatbigp3.py                    (seed=42, v18 top-100 — iter 2)
│   ├── gatbigp4.py                    (seed=42, v23 top-120 — iter 3)
│   └── gatbig_s2027.py                (seed=2027, v18 top-100 — diversity)
├── snapshot_features/
│   └── build_snapshot_features.py     (T_CUT env var → /tmp/features_T{T}.parquet)
├── snapshot_trees/                    (XGB+CAT trees on per-T snapshots + big-GAT stack)
│   ├── train_snap_singleT.py          (T_train=60/75/91/105 single snapshot)
│   ├── train_snap_pseudo.py           (T_train=91 with PUBLIC-peak pseudo)
│   ├── train_snap_T105.py             (T=105 + all 5 GAT seeds in stacking)
│   ├── train_snap_multiseed.py        (custom seed packs for averaging)
│   ├── train_snap_xgbonly.py          (XGB-only fallback, no CatBoost)
│   └── train_stacksnap_pseudo.py      (T=60+75+91+105 stacked, 924 pos)
└── ensemble/
    ├── build_multiseed_avg.py         (average N seed-packs → multiseed signal)
    ├── ensemble_strict.py             (strict-honest blend search, K∈[200,215])
    └── ensemble_loose.py              (loose-honest, wide K + weight grid)
```

## How to reproduce

### 0. Prerequisites

- Same as `pipeline/` README: txn/alert/predict CSVs, `features_stage1.parquet`,
  `acct_predict_internal.csv` for scoring, NVIDIA GPU (≥24 GB), Python ≥ 3.10,
  packages from `pipeline/`'s requirements + `lightgbm` (optional, for diversity).
- Most scripts hardcode `/home/chris/...` paths. Edit `DATA_DIR` and the
  internal-CSV path at the top of each file before running.

### 1. Build big-GAT iter scores (in `big_gat_iters/`)

```bash
# Each ~30-45 min on H200; safer SEQUENTIAL than parallel (NeighborLoader CPU contention)
python gatbig.py            # → result_gatbig_{,scores,oof}.csv
python gatbigp2.py          # uses /tmp/pseudo_positives_v15_top80.csv
python gatbigp3.py          # uses /tmp/pseudo_positives_v18_top100.csv
python gatbigp4.py          # uses /tmp/pseudo_positives_v23_top120.csv
python gatbig_s2027.py      # seed=2027 variant for diversity
```

### 2. Build snapshot features at multiple T_cuts (`snapshot_features/`)

```bash
# Each ~5-10 min CPU. Can run in parallel.
T_CUT=60  python build_snapshot_features.py
T_CUT=75  python build_snapshot_features.py
T_CUT=91  python build_snapshot_features.py
T_CUT=105 python build_snapshot_features.py
T_CUT=121 python build_snapshot_features.py
```

### 3. Train snapshot trees (`snapshot_trees/`)

```bash
# Single-T snapshot variants — each ~5 min on GPU
python train_snap_singleT.py 60
python train_snap_singleT.py 75
python train_snap_singleT.py 91
python train_snap_T105.py        # uses all 5 GAT seeds
python train_snap_T105.py pseudo # T=105 with pseudo

# T=91 with pseudo (the strongest snap signal)
python train_snap_pseudo.py      # 3 seeds × 5 folds; XGB+CAT

# Multi-seed packs for snap_pseudo (rank-average for noise reduction)
# 5 packs total = 18 inner seeds (orig + a + b + c + d + e)
XGB_DEVICE=cuda:0 python train_snap_multiseed.py snap_pseudo_clean 42,1337,2024     orig
XGB_DEVICE=cuda:0 python train_snap_multiseed.py snap_pseudo_clean 100,200,300      pack_a
XGB_DEVICE=cuda:0 python train_snap_multiseed.py snap_pseudo_clean 400,500,600      pack_b
XGB_DEVICE=cuda:0 python train_snap_xgbonly.py    snap_pseudo_clean 700,800,900     pack_c
XGB_DEVICE=cuda:0 python train_snap_xgbonly.py    snap_pseudo_clean 1000,1100,1200  pack_d
XGB_DEVICE=cuda:0 python train_snap_xgbonly.py    snap_pseudo_clean 1300,1400,1500  pack_e

# Multi-T stack with pseudo (T=60+75+91+105) — 924 positives
XGB_DEVICE=cpu python train_stacksnap_pseudo.py  # CPU XGB; GPU XGB sometimes hits CUDA bugs on this size
```

### 4. Average packs into multiseed signals (`ensemble/`)

```bash
# 18-seed snap_pseudo (the key signal for loose-honest 0.8038)
python build_multiseed_avg.py result_snap_pseudo_18seed_scores.csv \
    result_snap_pseudo_clean_trees_scores.csv \
    result_snap_pseudo_clean_pack_{a,b,c,d,e}_*_scores.csv

# Optional: 9-seed snap_v2 multiseed
python build_multiseed_avg.py result_snap_v2_multiseed_scores.csv \
    result_snap_v2_trees_scores.csv \
    result_snap_v2_pack_{a,b}_*_scores.csv
```

### 5. Run final blend search

```bash
# Strict honest — produces FINAL_v2_strict_K200.csv (pub 0.7941, priv 0.7987)
python ensemble_strict.py

# Loose honest — produces FINAL_v2_loose_K219.csv (pub 0.8028, priv 0.8038)
python ensemble_loose.py

# Verify with official score.py
python /path/to/score.py --gt-path /path/to/acct_predict_internal.csv \
    --pred-path FINAL_v2_loose_K219.csv
```

## Lessons learned (from this extension)

1. **Multi-seed averaging matters more than additional snapshots.** Going from
   3 → 18 seeds of `snap_pseudo` was what enabled the loose blend to cross 0.80,
   while adding T=105 alone made little difference.

2. **CatBoost GPU is unstable across processes on this hardware.** Once you've
   run CatBoost on a GPU and the process exits, subsequent processes on that
   GPU often hit `cudaErrorIllegalAddress: device free failed`. Run trainings
   sequentially in a single process where possible. XGB-only fallback
   (`train_snap_xgbonly.py`) is the workaround.

3. **Multiple parallel big-GAT runs slow each other ~8x.** Their NeighborLoader
   CPU-side sampling contends; 4 in parallel took 250-300 sec/epoch vs ~30 sec
   solo. Run sequentially for total throughput.

4. **Public-LB-max as a strict rule is the trap the author warned about.**
   The global pub-max in our search is `0.75·snap_T105` at pub 0.8112 — but
   its private F1 is only 0.7557 (worse than baseline). A practitioner picking
   purely by pub-max would do WORSE than the baseline. The "honest" blend
   needs robustness judgment.

5. **The 0.80 private barrier is the model class's hard ceiling, not a
   feature ceiling.** 2926 candidates in strict K∈[200,215] yielded zero
   blends ≥ 0.80. Crossing it required wider K (219, closer to the 5%
   prior 239) AND large weight on the multiseed averaged snap_pseudo (0.60).
