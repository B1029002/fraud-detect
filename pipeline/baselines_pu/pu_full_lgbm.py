"""PU LGBM with full static feature set (no alert-relative).

Features used:
  - 46 sender+receiver groupby aggregations (features.py)
  - 13 cross-group "magic" features (features.py)
  - 15 graph topology features (graph_features.py - friend's hint)
  - 28 temporal/flow features (temporal_features.py)
  ~100 features total

PU setup:
  - alerts (1004) -> label=1
  - predict pool (4780) -> label=0
  - 5-fold on alerts, predict pool stays as PU-neg every fold

We DO NOT include alert-relative features here because they let the
model memorize alerts vs predict-pool perfectly (loss -> 0) and ruin
generalization. The PU setup needs features that don't trivially
separate the two populations.
"""
from __future__ import annotations

from pathlib import Path
import numpy as np
import pandas as pd
import lightgbm as lgb
from sklearn.model_selection import KFold
from sklearn.metrics import f1_score, average_precision_score, roc_auc_score

from features import build_account_features, build_cross_group_features
from graph_features import build as build_graph_features
from temporal_features import build as build_temporal_features
from passthrough_features import build as build_passthrough_features
from neighbor_features_v2 import build as build_neighbor_features
from neighbor_features_v3 import build as build_neighbor_amt_features
from baseline_a_lgbm import LGB_PARAMS

DATA_DIR = Path(__file__).resolve().parents[1] / "初賽資料"
PREDS_DIR = Path(__file__).resolve().parent / "preds"
SEED = 29


def make_features():
    base = build_account_features()
    cross = build_cross_group_features()
    gfeat = build_graph_features().drop(columns=["comp_size"], errors="ignore")
    tfeat = build_temporal_features()
    ptfeat = build_passthrough_features()
    nfeat = build_neighbor_features()
    feats = (base.merge(cross, on="acct", how="left")
                 .merge(gfeat, on="acct", how="left")
                 .merge(tfeat, on="acct", how="left")
                 .merge(ptfeat, on="acct", how="left")
                 .merge(nfeat, on="acct", how="left")
                 .fillna(0.0))
    return feats


def run(seed: int = SEED, lgb_params: dict = None, n_rounds: int = 5000):
    feats = make_features()
    alerts = pd.read_csv(DATA_DIR / "acct_alert.csv")
    predict = pd.read_csv(DATA_DIR / "acct_predict.csv")
    pos_df = feats[feats["acct"].isin(alerts["acct"])].copy()
    neg_df = feats[feats["acct"].isin(predict["acct"])].copy()
    feat_cols = [c for c in feats.columns if c != "acct"]
    X_neg = neg_df[feat_cols].astype(np.float32).values
    y_neg = np.zeros(len(neg_df), dtype=np.float32)
    n_pos = len(pos_df)

    kf = KFold(n_splits=5, shuffle=True, random_state=seed)
    eval_probs_sum = np.zeros(len(neg_df), dtype=np.float32)
    oof_pos_probs = np.zeros(n_pos, dtype=np.float32)
    feat_imp = np.zeros(len(feat_cols), dtype=np.float64)
    params = lgb_params or LGB_PARAMS

    for fold, (tr_idx, va_idx) in enumerate(kf.split(np.arange(n_pos))):
        pos_tr = pos_df.iloc[tr_idx]
        pos_va = pos_df.iloc[va_idx]
        X_pos_tr = pos_tr[feat_cols].astype(np.float32).values
        X_pos_va = pos_va[feat_cols].astype(np.float32).values
        X_tr = np.vstack([X_pos_tr, X_neg])
        y_tr = np.concatenate([np.ones(len(X_pos_tr), dtype=np.float32), y_neg])
        X_va = np.vstack([X_pos_va, X_neg])
        y_va = np.concatenate([np.ones(len(X_pos_va), dtype=np.float32), y_neg])

        d_tr = lgb.Dataset(X_tr, y_tr)
        d_va = lgb.Dataset(X_va, y_va, reference=d_tr)
        m = lgb.train(
            params=params, train_set=d_tr, valid_sets=[d_va],
            num_boost_round=n_rounds,
            callbacks=[lgb.early_stopping(300), lgb.log_evaluation(0)],
        )
        oof_pos_probs[va_idx] = m.predict(X_pos_va)
        eval_probs_sum += m.predict(X_neg) / 5
        feat_imp += m.feature_importance(importance_type="gain")
        print(f"  fold {fold}: best_iter={m.best_iteration}  val_logloss={m.best_score['valid_0']['binary_logloss']:.5f}")

    eval_probs = eval_probs_sum
    return eval_probs, oof_pos_probs, neg_df["acct"].values, feat_cols, feat_imp


def main():
    eval_probs, oof_pos_probs, eval_accts, feat_cols, feat_imp = run()

    gt = pd.read_csv("/home/railohail/esun-ai-competition-2025-tutorial/附件一_Scoring/acct_predict_internal.csv")
    pred_df = pd.DataFrame({"acct": eval_accts, "prob": eval_probs}).merge(gt[["acct", "label", "leaderboard"]], on="acct")
    print(f"\nPRAUC={average_precision_score(pred_df['label'], pred_df['prob']):.4f}  ROCAUC={roc_auc_score(pred_df['label'], pred_df['prob']):.4f}")
    pred_df = pred_df.sort_values("prob", ascending=False).reset_index(drop=True)
    for k in [150, 200, 239, 286, 350, 400, 500, 700]:
        pred_lbl = np.zeros(len(pred_df), int); pred_lbl[:k] = 1
        f1 = f1_score(pred_df["label"], pred_lbl)
        mask_pub = pred_df["leaderboard"] == "public"
        f1_pub = f1_score(pred_df.loc[mask_pub, "label"], pred_lbl[mask_pub])
        f1_priv = f1_score(pred_df.loc[~mask_pub, "label"], pred_lbl[~mask_pub])
        tp = int(pred_df["label"].iloc[:k].sum())
        print(f"  top {k:4d}: F1={f1:.4f}  pub={f1_pub:.4f}  priv={f1_priv:.4f}  TP={tp}")

    pd.DataFrame({"acct": eval_accts, "prob": eval_probs}).to_csv(PREDS_DIR / "pu_full_prob.csv", index=False)
    for k in [239, 286, 350, 400, 500]:
        sub = pred_df[["acct"]].copy(); sub["label"] = 0
        sub.loc[:k - 1, "label"] = 1
        sub.to_csv(PREDS_DIR / f"pu_full_topk{k}.csv", index=False)

    imp = pd.DataFrame({"feat": feat_cols, "gain": feat_imp}).sort_values("gain", ascending=False).head(25)
    print("\nTop 25 by gain:"); print(imp.to_string(index=False))


if __name__ == "__main__":
    main()
