"""Build v20 = v11 pipeline but using pseudo-FraudGT scores.

Replaces fraudgt_score (and nbr_gat aggregations) with pseudo-FraudGT versions.
"""
import time
import numpy as np
import pandas as pd
import scipy.sparse as sp
from pathlib import Path

ROOT = Path(__file__).resolve().parent
ROOT_REPO = Path('/home/railohail/esun-ai-competition-2025-tutorial')
DATA = ROOT_REPO / 'V3.1/初賽資料'

NEW_COLS_NBR = [
    'nbr1_gat_mean', 'nbr1_gat_std', 'nbr1_gat_max', 'nbr1_gat_top3',
    'nbr1_gat_hi_cnt', 'nbr1_gat_count',
    'nbr2_gat_mean', 'nbr2_gat_max', 'nbr2_gat_hi_cnt',
    'nbr1_gat_delta',
]


def main():
    t0 = time.time()
    print("Loading pseudo-FraudGT outputs + txn...")
    oof = pd.read_csv(ROOT_REPO / 'result_gatbigp3_oof.csv').rename(columns={'fraudgt_oof': 'fraudgt_score'})
    test = pd.read_csv(ROOT_REPO / 'result_gatbigp3_scores.csv').rename(columns={'score': 'fraudgt_score'})
    score_map = pd.concat([oof, test], ignore_index=True).drop_duplicates('acct', keep='first')
    print(f"  pseudo score map: {len(score_map)} accts")
    txn = pd.read_csv(DATA / 'acct_transaction.csv')

    # Build adjacency
    print("Building graph T=121...")
    edges = txn[['from_acct', 'to_acct']].drop_duplicates()
    edges = edges[edges['from_acct'] != edges['to_acct']]
    all_acct = pd.unique(pd.concat([edges['from_acct'], edges['to_acct']], ignore_index=True))
    N = len(all_acct)
    acct2id = pd.Series(np.arange(N, dtype=np.int64), index=all_acct)
    s_id = acct2id.loc[edges['from_acct'].values].values
    t_id = acct2id.loc[edges['to_acct'].values].values
    rows = np.concatenate([s_id, t_id])
    cols = np.concatenate([t_id, s_id])
    A = sp.csr_matrix((np.ones(len(rows), dtype=np.float32), (rows, cols)), shape=(N, N))
    A.data = np.ones_like(A.data); A.eliminate_zeros()
    deg = np.asarray(A.sum(axis=1)).flatten()

    g = np.zeros(N, dtype=np.float32)
    gk = score_map.set_index('acct')['fraudgt_score']
    matched = [a for a in all_acct if a in gk.index]
    g[acct2id.loc[matched].values] = gk.loc[matched].values.astype(np.float32)

    print("Computing 1-hop nbr aggregations...")
    nbr_cnt = deg.clip(min=1)
    g_sum1 = A @ g
    g_mean1 = g_sum1 / nbr_cnt
    g_max1 = np.zeros(N, dtype=np.float32)
    indptr = A.indptr; indices = A.indices
    for i in range(N):
        ns = indices[indptr[i]:indptr[i+1]]
        if len(ns):
            g_max1[i] = g[ns].max()
    g2_sum = A @ (g * g)
    g_var1 = np.clip(g2_sum / nbr_cnt - g_mean1**2, 0, None)
    g_std1 = np.sqrt(g_var1)
    hi_mask = (g > 0.7).astype(np.float32)
    g_hi1 = A @ hi_mask
    g_top3 = g_max1

    print("Computing 2-hop nbr aggregations...")
    A2g_sum = A @ g_sum1
    A2_diag = np.asarray((A @ A).sum(axis=1)).flatten().clip(min=1)
    g_mean2 = A2g_sum / A2_diag
    g_max2 = A @ g_max1 / nbr_cnt
    g_hi2 = A @ g_hi1
    g_delta = g - g_mean1

    nbr_df = pd.DataFrame({
        'acct': all_acct,
        'nbr1_gat_mean': g_mean1, 'nbr1_gat_std': g_std1, 'nbr1_gat_max': g_max1,
        'nbr1_gat_top3': g_top3, 'nbr1_gat_hi_cnt': g_hi1.astype(np.float32),
        'nbr1_gat_count': nbr_cnt.astype(np.float32),
        'nbr2_gat_mean': g_mean2, 'nbr2_gat_max': g_max2, 'nbr2_gat_hi_cnt': g_hi2.astype(np.float32),
        'nbr1_gat_delta': g_delta,
    })
    print(f"  nbr aggregations: {nbr_df.shape}")

    # Build score_map for the direct fraudgt_score feature
    direct_score = score_map[['acct', 'fraudgt_score']]

    print("\nMerging into v9 train -> v12...")
    tr9 = pd.read_parquet(ROOT / 'feats_train_v9.parquet')
    tr12 = tr9.merge(direct_score, on='acct', how='left')
    tr12['fraudgt_score'] = tr12['fraudgt_score'].fillna(0)
    tr12 = tr12.merge(nbr_df, on='acct', how='left')
    for c in NEW_COLS_NBR:
        tr12[c] = tr12[c].fillna(0)
    tr12.to_parquet(ROOT / 'feats_train_v20.parquet', index=False)
    print(f"  v12 train: {tr12.shape}")

    print("Merging into v9 test -> v12...")
    te9 = pd.read_parquet(ROOT / 'feats_test_v9.parquet')
    te12 = te9.merge(direct_score, on='acct', how='left')
    te12['fraudgt_score'] = te12['fraudgt_score'].fillna(0)
    te12 = te12.merge(nbr_df, on='acct', how='left')
    for c in NEW_COLS_NBR:
        te12[c] = te12[c].fillna(0)
    te12.to_parquet(ROOT / 'feats_test_v20.parquet', index=False)
    print(f"  v12 test: {te12.shape}")

    extras_path = ROOT / 'feats_train_extra_45_105_v9.parquet'
    if extras_path.exists():
        ex9 = pd.read_parquet(extras_path)
        ex12 = ex9.merge(direct_score, on='acct', how='left')
        ex12['fraudgt_score'] = ex12['fraudgt_score'].fillna(0)
        ex12 = ex12.merge(nbr_df, on='acct', how='left')
        for c in NEW_COLS_NBR:
            ex12[c] = ex12[c].fillna(0)
        ex12.to_parquet(ROOT / 'feats_train_extra_45_105_v20.parquet', index=False)

    print(f"\nDone in {time.time()-t0:.0f}s")


if __name__ == '__main__':
    main()
