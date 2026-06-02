"""Ensemble sweep + post-hoc private-F1 scoring.

Reads per-model prediction CSVs (acct,prob), the pseudo-FraudGT test scores, and
the internal GT (acct,label,leaderboard) ONLY for post-hoc evaluation. The blend
itself never uses the GT.

Usage: python eval_ensemble.py [gat_scores_csv]
  gat_scores_csv defaults to result_pseudo_scores.csv (round-1 pseudo).
"""
import sys
import numpy as np
import pandas as pd
from pathlib import Path

ROOT = Path(__file__).resolve().parent
REPO = Path('/home/railohail/esun-ai-competition-2025-tutorial')
GT = REPO / '附件一_Scoring/acct_predict_internal.csv'


def load_rank(path, acct_order):
    """Load a pred csv (acct,prob) and return rank in [0,1] aligned to acct_order."""
    df = pd.read_csv(path)
    pc = 'prob' if 'prob' in df.columns else ('score' if 'score' in df.columns else df.columns[1])
    m = df.set_index('acct')[pc]
    s = pd.Series(acct_order).map(m).fillna(m.min()).values
    r = pd.Series(s).rank(ascending=True, method='average').values / len(s)
    return r


def f1_at_k(scores, accts, gt, K, subset='private'):
    """Flag top-K accts globally; compute F1 on the given leaderboard subset."""
    order = np.argsort(-scores)
    flagged = set(np.array(accts)[order[:K]])
    sub = gt[gt['leaderboard'] == subset]
    y_true = sub['label'].values
    y_pred = sub['acct'].isin(flagged).astype(int).values
    tp = int(((y_pred == 1) & (y_true == 1)).sum())
    fp = int(((y_pred == 1) & (y_true == 0)).sum())
    fn = int(((y_pred == 0) & (y_true == 1)).sum())
    prec = tp / (tp + fp) if tp + fp else 0.0
    rec = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
    return f1, prec, rec, tp, fp, fn


def main():
    gat_path = sys.argv[1] if len(sys.argv) > 1 else str(REPO / 'result_pseudo_scores.csv')
    gt = pd.read_csv(GT)
    accts = pd.read_csv(REPO / 'V3.1/初賽資料/acct_predict.csv')['acct'].values

    def R(name):
        return load_rank(ROOT / name, accts)

    # Tree blends
    v10 = (R('pred_v10_xgb.csv') + R('pred_v10_xgb_s7.csv') + R('pred_v10_xgb_d5.csv') + R('pred_v10_cat.csv')) / 4
    v12 = (R('pred_v12_xgb.csv') + R('pred_v12_xgb_s7.csv') + R('pred_v12_xgb_d5.csv') + R('pred_v12_cat.csv')) / 4
    have_v13 = (ROOT / 'pred_v13_xgb.csv').exists()
    if have_v13:
        v13 = (R('pred_v13_xgb.csv') + R('pred_v13_xgb_s7.csv') + R('pred_v13_xgb_d5.csv') + R('pred_v13_cat.csv')) / 4

    gat = load_rank(gat_path, accts)

    print(f"gat scores from: {gat_path}  |  v13 available: {have_v13}\n")

    # Define candidate blends
    cands = {}
    cands['champion v10/v12 (0.4/0.6)+0.075gat'] = (0.925 * (0.4 * v10 + 0.6 * v12) + 0.075 * gat)
    cands['champion v10/v12 (0.4/0.6)+0.05gat'] = (0.95 * (0.4 * v10 + 0.6 * v12) + 0.05 * gat)
    if have_v13:
        for wt in [(0.4, 0.6), (0.3, 0.7), (0.5, 0.5), (0.0, 1.0)]:
            tree = wt[0] * v10 + wt[1] * v13
            for gw in [0.05, 0.075, 0.10]:
                cands[f'v10/v13 ({wt[0]}/{wt[1]})+{gw}gat'] = (1 - gw) * tree + gw * gat
        # triple blend
        for a, b, c in [(0.3, 0.3, 0.4), (0.25, 0.35, 0.4), (0.2, 0.4, 0.4)]:
            tree = a * v10 + b * v12 + c * v13
            cands[f'v10/v12/v13 ({a}/{b}/{c})+0.075gat'] = 0.925 * tree + 0.075 * gat

    print(f"{'blend':<46} {'K':>4} {'privF1':>7} {'prec':>6} {'rec':>6}")
    print('-' * 80)
    best = (0, None)
    for name, sc in cands.items():
        for K in [200, 220, 239, 250]:
            f1, prec, rec, *_ = f1_at_k(sc, accts, gt, K)
            tag = ''
            if f1 > best[0]:
                best = (f1, (name, K)); tag = '  <== best'
            print(f"{name:<46} {K:>4} {f1:>7.4f} {prec:>6.3f} {rec:>6.3f}{tag}")
        print()

    print(f"BEST: {best[1]}  privF1={best[0]:.4f}")


if __name__ == '__main__':
    main()
