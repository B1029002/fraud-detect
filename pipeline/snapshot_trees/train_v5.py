"""Train XGB on v5 features (v4 + temporal patterns) with pseudo-labeling.

Pipeline:
  1. Train XGB 5-fold on hard-neg-filtered data
  2. Optionally do pseudo-labeling: add top-K test predictions as positives, retrain
  3. Report top-K F1
"""
import argparse, time
import numpy as np
import pandas as pd
from pathlib import Path
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import f1_score, average_precision_score, roc_auc_score
import xgboost as xgb
import warnings
warnings.filterwarnings('ignore')

ROOT = Path(__file__).resolve().parent
GT_PATH = Path("/home/railohail/esun-ai-competition-2025-tutorial/附件一_Scoring/acct_predict_internal.csv")


def fit_xgb(Xtr, y, Xte, n_splits=5, seed=42, params=None):
    pos_w = (len(y) - y.sum()) / max(y.sum(), 1)
    base = {
        'n_estimators': 2000, 'learning_rate': 0.03, 'max_depth': 7,
        'subsample': 0.85, 'colsample_bytree': 0.85, 'reg_lambda': 1.0,
        'scale_pos_weight': pos_w, 'tree_method': 'hist', 'device': 'cuda',
        'eval_metric': 'logloss', 'early_stopping_rounds': 100, 'random_state': seed,
    }
    if params:
        base.update(params)
    oof = np.zeros(len(Xtr), dtype=np.float32)
    pred = np.zeros(len(Xte), dtype=np.float32)
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    for fold, (tr, va) in enumerate(skf.split(Xtr, y)):
        t0 = time.time()
        m = xgb.XGBClassifier(**base)
        m.fit(Xtr.iloc[tr], y[tr], eval_set=[(Xtr.iloc[va], y[va])], verbose=False)
        oof[va] = m.predict_proba(Xtr.iloc[va])[:, 1]
        pred += m.predict_proba(Xte)[:, 1] / n_splits
        print(f'  fold {fold}: best={m.best_iteration} ({time.time()-t0:.1f}s)')
    return oof, pred


def hard_neg_filter(train, y, test, q=0.05):
    if 'send_cnt' not in train.columns or 'recv_cnt' not in train.columns:
        return train, y
    act_test = test['send_cnt'] + test['recv_cnt']
    cutoff = float(np.quantile(act_test, q))
    act_train = train['send_cnt'] + train['recv_cnt']
    keep = (y == 1) | (act_train >= cutoff)
    print(f'[hard-neg] cutoff={cutoff:.1f}, kept {keep.sum()}/{len(train)} pos={int(y[keep].sum())}')
    return train[keep].reset_index(drop=True), y[keep]


def evaluate(test_accts, pred, label=""):
    gt = pd.read_csv(GT_PATH)
    df = pd.DataFrame({'acct': test_accts, 'p': pred}).merge(gt, on='acct')
    print(f'\n{label}PRAUC={average_precision_score(df["label"], df["p"]):.4f}  ROC={roc_auc_score(df["label"], df["p"]):.4f}')
    df = df.sort_values('p', ascending=False).reset_index(drop=True)
    for k in [200, 239, 286, 300, 350, 400, 500]:
        pr = np.zeros(len(df), int); pr[:k] = 1
        f1 = f1_score(df['label'], pr)
        m_pub = df['leaderboard'] == 'public'
        f1_pub = f1_score(df.loc[m_pub, 'label'], pr[m_pub])
        f1_priv = f1_score(df.loc[~m_pub, 'label'], pr[~m_pub])
        tp = int(df['label'].iloc[:k].sum())
        print(f'  top {k:4d}: F1={f1:.4f}  pub={f1_pub:.4f}  priv={f1_priv:.4f}  TP={tp}')
    return df


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--train', default=str(ROOT / 'feats_train_v5.parquet'))
    ap.add_argument('--test', default=str(ROOT / 'feats_test_v5.parquet'))
    ap.add_argument('--pseudo', type=int, default=30)
    ap.add_argument('--name', default='v5')
    args = ap.parse_args()

    train = pd.read_parquet(args.train)
    test = pd.read_parquet(args.test)
    y = train['__y__'].values
    drop = ['acct', '__y__', 'T_cut', 'is_esun']
    feat_cols = [c for c in train.columns if c not in drop and c in test.columns]
    print(f'features={len(feat_cols)}, train={train.shape}, test={test.shape}, pos={int(y.sum())}')

    train, y = hard_neg_filter(train, y, test, q=0.05)
    Xtr = train[feat_cols].astype('float32').replace([np.inf, -np.inf], 0).fillna(0)
    Xte = test[feat_cols].astype('float32').replace([np.inf, -np.inf], 0).fillna(0)

    print('\n=== XGB v5 (first pass) ===')
    oof, pred = fit_xgb(Xtr, y, Xte, n_splits=5)
    evaluate(test['acct'].values, pred, label="[v5 base] ")

    pd.DataFrame({'acct': test['acct'].values, 'prob': pred}).to_csv(ROOT / f'pred_{args.name}.csv', index=False)
    pred_df = pd.DataFrame({'acct': test['acct'].values, 'p': pred}).sort_values('p', ascending=False).reset_index(drop=True)
    for k in [286, 300, 350, 400]:
        sub = pred_df[['acct']].copy(); sub['label'] = 0
        sub.loc[:k - 1, 'label'] = 1
        sub.to_csv(ROOT / f'sub_{args.name}_topk{k}.csv', index=False)

    # Pseudo-labeling
    if args.pseudo > 0:
        print(f'\n=== Pseudo-labeling top {args.pseudo} ===')
        idx_top = np.argsort(-pred)[:args.pseudo]
        pseudo_X = Xte.iloc[idx_top].copy()
        Xtr_aug = pd.concat([Xtr, pseudo_X], ignore_index=True)
        y_aug = np.concatenate([y, np.ones(len(idx_top), dtype=int)])
        print(f'  augmented train: {len(Xtr_aug)}, pos: {int(y_aug.sum())}')
        oof2, pred2 = fit_xgb(Xtr_aug, y_aug, Xte, n_splits=5)
        evaluate(test['acct'].values, pred2, label="[v5+pseudo] ")
        pd.DataFrame({'acct': test['acct'].values, 'prob': pred2}).to_csv(ROOT / f'pred_{args.name}_pseudo.csv', index=False)
        pred_df = pd.DataFrame({'acct': test['acct'].values, 'p': pred2}).sort_values('p', ascending=False).reset_index(drop=True)
        for k in [286, 300, 350, 400]:
            sub = pred_df[['acct']].copy(); sub['label'] = 0
            sub.loc[:k - 1, 'label'] = 1
            sub.to_csv(ROOT / f'sub_{args.name}_pseudo_topk{k}.csv', index=False)


if __name__ == '__main__':
    main()
