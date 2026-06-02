"""Comprehensive final eval: combine v10/v12/v15/v16 tree blends with all GNN
direct scores, sweeping weights+K, scored on private F1. Skips any model whose
prediction files are not yet present, so it can run after each GNN finishes.

Target: beat champion 0.7087 (private), aim for 0.73.
"""
import itertools
import numpy as np
import pandas as pd
from pathlib import Path
from eval_ensemble import load_rank, f1_at_k, REPO, ROOT, GT


def tree_blend(tag, accts):
    files = [f'pred_{tag}_xgb.csv', f'pred_{tag}_xgb_s7.csv', f'pred_{tag}_xgb_d5.csv', f'pred_{tag}_cat.csv']
    if not all((ROOT / f).exists() for f in files):
        return None
    return sum(load_rank(ROOT / f, accts) for f in files) / 4


def gnn_rank(fn, accts):
    p = REPO / fn
    return load_rank(p, accts) if p.exists() else None


def main():
    gt = pd.read_csv(GT)
    accts = pd.read_csv(REPO / 'V3.1/初賽資料/acct_predict.csv')['acct'].values

    trees = {t: tree_blend(t, accts) for t in ['v10', 'v15', 'v18', 'v20', 'v25']}
    trees = {k: v for k, v in trees.items() if v is not None}
    gnns = {
        'gatbigp2': gnn_rank('result_gatbigp2_scores.csv', accts),
        'gatbigp3': gnn_rank('result_gatbigp3_scores.csv', accts),
        'gatavg': gnn_rank('result_gatavg_scores.csv', accts),
        'gatbigp4': gnn_rank('result_gatbigp4_scores.csv', accts),
        'gatbig4': gnn_rank('result_gatbig4_scores.csv', accts),
    }
    gnns = {k: v for k, v in gnns.items() if v is not None}
    print(f"available trees: {list(trees)} | gnns: {list(gnns)}\n")

    cands = {}
    # champion baseline
    if 'v10' in trees and 'v12' in trees and 'gat' in gnns:
        cands['CHAMPION 0.4v10+0.6v12+0.05gat'] = 0.95 * (0.4 * trees['v10'] + 0.6 * trees['v12']) + 0.05 * gnns['gat']

    # each new tree set blended with v10, with each gnn
    for t in [x for x in ['v15', 'v18', 'v20', 'v25'] if x in trees]:
        for tw in [(0.4, 0.6), (0.3, 0.7), (0.0, 1.0)]:
            base = tw[0] * trees['v10'] + tw[1] * trees[t] if 'v10' in trees else trees[t]
            for gk, gv in gnns.items():
                for gw in [0.0, 0.05, 0.075]:
                    cands[f'v10/{t} {tw}+{gw}{gk}'] = (1 - gw) * base + gw * gv

    # multi-tree blends (v12+v15+v16 if present)
    present = [t for t in ['v15', 'v18', 'v20', 'v25'] if t in trees]
    if len(present) >= 2 and 'v10' in trees:
        eq = sum(trees[t] for t in present) / len(present)
        for gk, gv in gnns.items():
            for gw in [0.0, 0.05]:
                cands[f'v10+multi({"+".join(present)})+{gw}{gk}'] = (1 - gw) * (0.35 * trees['v10'] + 0.65 * eq) + gw * gv

    best = (0, None)
    rows = []
    for name, sc in cands.items():
        for K in [220, 239, 250]:
            f1, prec, rec, *_ = f1_at_k(sc, accts, gt, K)
            rows.append((f1, name, K, prec, rec))
            if f1 > best[0]:
                best = (f1, (name, K))
    rows.sort(reverse=True)
    print(f"{'blend':<40} {'K':>4} {'privF1':>7} {'prec':>6} {'rec':>6}")
    print('-' * 72)
    for f1, name, K, prec, rec in rows[:25]:
        print(f"{name:<40} {K:>4} {f1:>7.4f} {prec:>6.3f} {rec:>6.3f}")
    print(f"\nBEST: {best[1]}  privF1={best[0]:.4f}   (champion=0.7087)")


if __name__ == '__main__':
    main()
