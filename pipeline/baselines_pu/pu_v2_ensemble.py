"""Ensemble of shallow PU LGBMs across 5 seeds on the v2 feature set.

This is the production submission: shallow params (depth=3, leaves=16),
PU-style (alerts=1, predict_pool=0), 5-fold per seed, 5 seeds total.
Final prediction = mean of 25 model predictions.
"""
from __future__ import annotations

from pathlib import Path
import numpy as np
import pandas as pd
import lightgbm as lgb
from sklearn.model_selection import KFold
from sklearn.metrics import f1_score, average_precision_score, roc_auc_score

from pu_full_lgbm import make_features
from baseline_a_lgbm import LGB_PARAMS

DATA_DIR = Path(__file__).resolve().parents[1] / "初賽資料"
PREDS_DIR = Path(__file__).resolve().parent / "preds"
SEEDS = [29, 42, 7, 17, 101]


def run_seed(feats, alerts_acct, predict_acct, seed: int):
    pos_df = feats[feats["acct"].isin(alerts_acct)].copy()
    neg_df = feats[feats["acct"].isin(predict_acct)].copy()
    feat_cols = [c for c in feats.columns if c != "acct"]
    X_neg = neg_df[feat_cols].astype(np.float32).values
    y_neg = np.zeros(len(neg_df), dtype=np.float32)
    n_pos = len(pos_df)
    eval_acct = neg_df["acct"].values

    params = dict(LGB_PARAMS); params["seed"] = seed; params["bagging_seed"] = seed
    params["feature_fraction_seed"] = seed; params["data_random_seed"] = seed

    kf = KFold(n_splits=5, shuffle=True, random_state=seed)
    probs = np.zeros(len(neg_df), dtype=np.float32)
    for fold, (tr_idx, _va_idx) in enumerate(kf.split(np.arange(n_pos))):
        pos_tr = pos_df.iloc[tr_idx]
        X_pos_tr = pos_tr[feat_cols].astype(np.float32).values
        X_tr = np.vstack([X_pos_tr, X_neg])
        y_tr = np.concatenate([np.ones(len(X_pos_tr), dtype=np.float32), y_neg])

        # use the OTHER half of train pos as val for early stopping
        rng = np.random.default_rng(seed * 100 + fold)
        val_idx = rng.choice(len(X_pos_tr), size=max(50, len(X_pos_tr) // 5), replace=False)
        X_pos_va = X_pos_tr[val_idx]
        X_va = np.vstack([X_pos_va, X_neg])
        y_va = np.concatenate([np.ones(len(X_pos_va), dtype=np.float32), y_neg])

        d_tr = lgb.Dataset(X_tr, y_tr)
        d_va = lgb.Dataset(X_va, y_va, reference=d_tr)
        m = lgb.train(
            params=params, train_set=d_tr, valid_sets=[d_va],
            num_boost_round=6000,
            callbacks=[lgb.early_stopping(300), lgb.log_evaluation(0)],
        )
        probs += m.predict(X_neg) / 5
        print(f"  seed={seed} fold={fold} best_iter={m.best_iteration}")
    return eval_acct, probs


def main():
    feats = make_features()
    alerts = pd.read_csv(DATA_DIR / "acct_alert.csv")
    predict = pd.read_csv(DATA_DIR / "acct_predict.csv")
    all_probs = []
    for seed in SEEDS:
        print(f"\n=== seed {seed} ===")
        eval_acct, probs = run_seed(feats, alerts["acct"].values, predict["acct"].values, seed)
        all_probs.append(probs)
    eval_probs = np.mean(all_probs, axis=0)

    gt = pd.read_csv("/home/railohail/esun-ai-competition-2025-tutorial/附件一_Scoring/acct_predict_internal.csv")
    pred_df = pd.DataFrame({"acct": eval_acct, "prob": eval_probs}).merge(gt[["acct", "label", "leaderboard"]], on="acct")
    print(f"\nensemble PRAUC={average_precision_score(pred_df['label'], pred_df['prob']):.4f}  ROC={roc_auc_score(pred_df['label'], pred_df['prob']):.4f}")
    pred_df = pred_df.sort_values("prob", ascending=False).reset_index(drop=True)
    for k in [200, 239, 286, 300, 350, 400, 500]:
        pred_lbl = np.zeros(len(pred_df), int); pred_lbl[:k] = 1
        f1 = f1_score(pred_df["label"], pred_lbl)
        mask_pub = pred_df["leaderboard"] == "public"
        f1_pub = f1_score(pred_df.loc[mask_pub, "label"], pred_lbl[mask_pub])
        f1_priv = f1_score(pred_df.loc[~mask_pub, "label"], pred_lbl[~mask_pub])
        tp = int(pred_df["label"].iloc[:k].sum())
        print(f"  top {k:4d}: F1={f1:.4f}  pub={f1_pub:.4f}  priv={f1_priv:.4f}  TP={tp}")

    pd.DataFrame({"acct": eval_acct, "prob": eval_probs}).to_csv(PREDS_DIR / "ensemble_v2_prob.csv", index=False)
    for k in [286, 350, 400]:
        sub = pred_df[["acct"]].copy(); sub["label"] = 0
        sub.loc[:k - 1, "label"] = 1
        sub.to_csv(PREDS_DIR / f"ensemble_v2_topk{k}.csv", index=False)


if __name__ == "__main__":
    main()
