"""Train XGB on v11 features (v9 + FraudGT stacking score).

Builds 3 XGB variants (seed=42/depth=7, seed=7/depth=7, seed=42/depth=5) +
1 CatBoost variant, then evaluates each + the rank ensemble with v2_pu.
"""
import time
import numpy as np
import pandas as pd
from pathlib import Path
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import f1_score, average_precision_score, roc_auc_score
import xgboost as xgb
from catboost import CatBoostClassifier
import warnings
warnings.filterwarnings('ignore')

ROOT = Path(__file__).resolve().parent
GT_PATH = Path('/home/railohail/esun-ai-competition-2025-tutorial/附件一_Scoring/acct_predict_internal.csv')


def hard_neg_filter(train, y, test, q=0.05):
    if 'send_cnt' not in train.columns or 'recv_cnt' not in train.columns:
        return train, y
    act_test = test['send_cnt'] + test['recv_cnt']
    cutoff = float(np.quantile(act_test, q))
    act_train = train['send_cnt'] + train['recv_cnt']
    keep = (y == 1) | (act_train >= cutoff)
    print(f'[hard-neg] cutoff={cutoff:.1f} kept={int(keep.sum())}/{len(train)} pos={int(y[keep].sum())}')
    return train[keep].reset_index(drop=True), y[keep]


def fit_xgb(Xtr, y, Xte, n_splits=5, seed=42, depth=7):
    pos_w = (len(y) - y.sum()) / max(y.sum(), 1)
    oof = np.zeros(len(Xtr), dtype=np.float32)
    pred = np.zeros(len(Xte), dtype=np.float32)
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    for fold, (tr, va) in enumerate(skf.split(Xtr, y)):
        t0 = time.time()
        m = xgb.XGBClassifier(
            n_estimators=2000, learning_rate=0.03, max_depth=depth,
            subsample=0.85, colsample_bytree=0.85, reg_lambda=1.0,
            scale_pos_weight=pos_w, tree_method='hist', device='cuda',
            eval_metric='logloss', early_stopping_rounds=100, random_state=seed,
        )
        m.fit(Xtr.iloc[tr], y[tr], eval_set=[(Xtr.iloc[va], y[va])], verbose=False)
        oof[va] = m.predict_proba(Xtr.iloc[va])[:, 1]
        pred += m.predict_proba(Xte)[:, 1] / n_splits
        print(f'  [XGB s={seed} d={depth} f{fold}] best={m.best_iteration} ({time.time()-t0:.1f}s)')
    return oof, pred


def fit_cat(Xtr, y, Xte, n_splits=5, seed=42):
    pos_w = (len(y) - y.sum()) / max(y.sum(), 1)
    oof = np.zeros(len(Xtr), dtype=np.float32)
    pred = np.zeros(len(Xte), dtype=np.float32)
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    for fold, (tr, va) in enumerate(skf.split(Xtr, y)):
        t0 = time.time()
        m = CatBoostClassifier(
            iterations=2000, learning_rate=0.03, depth=7,
            l2_leaf_reg=3.0, scale_pos_weight=pos_w,
            task_type='GPU', devices='0',
            verbose=0, early_stopping_rounds=100, random_seed=seed,
        )
        m.fit(Xtr.iloc[tr], y[tr], eval_set=(Xtr.iloc[va], y[va]))
        oof[va] = m.predict_proba(Xtr.iloc[va])[:, 1]
        pred += m.predict_proba(Xte)[:, 1] / n_splits
        print(f'  [CAT f{fold}] best={m.get_best_iteration()} ({time.time()-t0:.1f}s)')
    return oof, pred


def evaluate(test_accts, pred, label=""):
    gt = pd.read_csv(GT_PATH)
    df = pd.DataFrame({'acct': test_accts, 'p': pred}).merge(gt, on='acct')
    print(f'\n{label}  PRAUC={average_precision_score(df["label"], df["p"]):.4f}  ROC={roc_auc_score(df["label"], df["p"]):.4f}')
    df = df.sort_values('p', ascending=False).reset_index(drop=True)
    for k in [180, 200, 220, 239, 260, 286]:
        pr = np.zeros(len(df), int); pr[:k] = 1
        f1 = f1_score(df['label'], pr)
        priv = f1_score(df.loc[df.leaderboard != 'public', 'label'], pr[df.leaderboard != 'public'])
        pub = f1_score(df.loc[df.leaderboard == 'public', 'label'], pr[df.leaderboard == 'public'])
        print(f'  top {k:4d}: F1={f1:.4f}  pub={pub:.4f}  priv={priv:.4f}')


def main():
    print("Loading v11 features...")
    train = pd.read_parquet(ROOT / 'feats_train_v11.parquet')
    test = pd.read_parquet(ROOT / 'feats_test_v11.parquet')
    print(f'train: {train.shape}, test: {test.shape}, pos={int(train["__y__"].sum())}')

    y = train['__y__'].values
    drop = ['acct', '__y__', 'T_cut', 'is_esun']
    feat_cols = [c for c in train.columns if c not in drop and c in test.columns]
    print(f'features: {len(feat_cols)}')

    train, y = hard_neg_filter(train, y, test, q=0.05)
    Xtr = train[feat_cols].astype('float32').replace([np.inf, -np.inf], 0).fillna(0)
    Xte = test[feat_cols].astype('float32').replace([np.inf, -np.inf], 0).fillna(0)
    print(f'train={Xtr.shape}, pos={int(y.sum())}')

    print('\n=== XGB v11 (seed=42, depth=7) ===')
    _, pred_x = fit_xgb(Xtr, y, Xte, n_splits=5, seed=42, depth=7)
    pd.DataFrame({'acct': test['acct'].values, 'prob': pred_x}).to_csv(ROOT / 'pred_v11_xgb.csv', index=False)
    evaluate(test['acct'].values, pred_x, '[v11 XGB s42 d7]')

    print('\n=== XGB v11 (seed=7, depth=7) ===')
    _, pred_x2 = fit_xgb(Xtr, y, Xte, n_splits=5, seed=7, depth=7)
    pd.DataFrame({'acct': test['acct'].values, 'prob': pred_x2}).to_csv(ROOT / 'pred_v11_xgb_s7.csv', index=False)
    evaluate(test['acct'].values, pred_x2, '[v11 XGB s7 d7]')

    print('\n=== XGB v11 (seed=42, depth=5) ===')
    _, pred_x3 = fit_xgb(Xtr, y, Xte, n_splits=5, seed=42, depth=5)
    pd.DataFrame({'acct': test['acct'].values, 'prob': pred_x3}).to_csv(ROOT / 'pred_v11_xgb_d5.csv', index=False)
    evaluate(test['acct'].values, pred_x3, '[v11 XGB s42 d5]')

    print('\n=== CatBoost v11 ===')
    _, pred_c = fit_cat(Xtr, y, Xte, n_splits=5, seed=42)
    pd.DataFrame({'acct': test['acct'].values, 'prob': pred_c}).to_csv(ROOT / 'pred_v11_cat.csv', index=False)
    evaluate(test['acct'].values, pred_c, '[v11 CAT]')

    # Internal rank ensemble of XGB variants
    r1 = pd.Series(pred_x).rank(method='min', ascending=True).values
    r2 = pd.Series(pred_x2).rank(method='min', ascending=True).values
    r3 = pd.Series(pred_x3).rank(method='min', ascending=True).values
    rc = pd.Series(pred_c).rank(method='min', ascending=True).values
    ens_xgb = (r1 + r2 + r3) / 3
    evaluate(test['acct'].values, ens_xgb, '[v11 XGB rank avg]')
    ens_all = (r1 + r2 + r3 + rc) / 4
    evaluate(test['acct'].values, ens_all, '[v11 XGB+CAT rank avg]')

    # Final ensemble with v2_pu
    v2 = pd.read_csv('/home/railohail/esun-ai-competition-2025-tutorial/V3.1/baselines/preds/ensemble_v2_prob.csv')
    v2 = v2.rename(columns={'prob': 'p_v2'})
    df = pd.DataFrame({'acct': test['acct'].values, 'p_xgb_avg': ens_xgb, 'p_all_avg': ens_all}).merge(v2, on='acct')
    df['r_xgb_avg'] = df['p_xgb_avg'].rank(method='min', ascending=True) / len(df)
    df['r_all_avg'] = df['p_all_avg'].rank(method='min', ascending=True) / len(df)
    df['r_v2'] = df['p_v2'].rank(method='min', ascending=True) / len(df)
    df['ens_final'] = 0.5 * df['r_xgb_avg'] + 0.5 * df['r_v2']
    evaluate(df['acct'].values, df['ens_final'].values, '[FINAL: v11 XGB avg + v2_pu]')

    df['ens_with_cat'] = 0.5 * df['r_all_avg'] + 0.5 * df['r_v2']
    evaluate(df['acct'].values, df['ens_with_cat'].values, '[FINAL: v11 XGB+CAT + v2_pu]')


if __name__ == '__main__':
    main()
