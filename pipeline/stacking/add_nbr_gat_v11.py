"""V11: neighbor aggregations of FraudGT score (IEEE 'magic' trick adapted to graph).

For each acct, compute aggregations of fraudgt_score over its 1-hop and 2-hop
neighbors (undirected). Trees then see 'what's the GAT signal saying about my
neighborhood' as input, similar to IEEE's group-aggregated UID features.

Computed at T=121 only (matches inference graph).
"""
import time
import numpy as np
import pandas as pd
import scipy.sparse as sp
from pathlib import Path

ROOT = Path(__file__).resolve().parent
ROOT_REPO = Path('/home/railohail/esun-ai-competition-2025-tutorial')
DATA = Path('/home/railohail/esun-ai-competition-2025-tutorial/V3.1/初賽資料')

NEW_COLS = [
    'nbr1_gat_mean', 'nbr1_gat_std', 'nbr1_gat_max', 'nbr1_gat_top3',
    'nbr1_gat_hi_cnt', 'nbr1_gat_count',
    'nbr2_gat_mean', 'nbr2_gat_max', 'nbr2_gat_hi_cnt',
    'nbr1_gat_delta',  # (acct's gat - mean of neighbors')
]


def main():
    t0 = time.time()
    print("Loading txn + FraudGT score map...")
    txn = pd.read_csv(DATA / 'acct_transaction.csv')

    # Use single-best seed (s42, highest PRAUC). Stacking with this won at priv=0.6779.
    oof = pd.read_csv(ROOT_REPO / 'result_oof.csv').rename(columns={'fraudgt_oof': 'fraudgt_score'})
    test = pd.read_csv(ROOT_REPO / 'result_scores.csv').rename(columns={'score': 'fraudgt_score'})
    score_map = pd.concat([oof, test], ignore_index=True).drop_duplicates('acct', keep='first')
    print(f"  score map: {len(score_map)} accts")

    # Build adjacency: undirected, dedup edges
    print("Building graph at T=121...")
    edges = txn[['from_acct', 'to_acct']].drop_duplicates()
    edges = edges[edges['from_acct'] != edges['to_acct']]
    all_acct = pd.unique(pd.concat([edges['from_acct'], edges['to_acct']], ignore_index=True))
    N = len(all_acct)
    acct2id = pd.Series(np.arange(N, dtype=np.int64), index=all_acct)
    print(f"  nodes: {N}, dedup edges: {len(edges)}")

    s_id = acct2id.loc[edges['from_acct'].values].values
    t_id = acct2id.loc[edges['to_acct'].values].values
    rows = np.concatenate([s_id, t_id])
    cols = np.concatenate([t_id, s_id])
    data = np.ones(len(rows), dtype=np.float32)
    A = sp.csr_matrix((data, (rows, cols)), shape=(N, N))
    A.data = np.ones_like(A.data); A.eliminate_zeros()

    deg = np.asarray(A.sum(axis=1)).flatten()
    print(f"  avg degree: {deg.mean():.1f}, max degree: {deg.max()}")

    # Build fraudgt vector indexed by node
    g = np.zeros(N, dtype=np.float32)
    g_known = score_map.set_index('acct')['fraudgt_score']
    matched_accts = [a for a in all_acct if a in g_known.index]
    g[acct2id.loc[matched_accts].values] = g_known.loc[matched_accts].values.astype(np.float32)
    n_known = (g > 0).sum()
    print(f"  fraudgt known for {n_known}/{N} accts ({n_known/N*100:.1f}%)")

    print("Computing 1-hop aggregations...")
    # Sum over neighbors
    g_sum1 = A @ g
    nbr_cnt = deg.clip(min=1)
    g_mean1 = g_sum1 / nbr_cnt

    # Max over neighbors: use sparse trick - for each row of A, find max of g[col_indices]
    print("  ... max over neighbors")
    g_max1 = np.zeros(N, dtype=np.float32)
    # Iterate row by row using csr indptr/indices
    indptr = A.indptr; indices = A.indices
    for i in range(N):
        ns = indices[indptr[i]:indptr[i+1]]
        if len(ns) > 0:
            g_max1[i] = g[ns].max()

    # Std over neighbors
    print("  ... std over neighbors")
    g2_sum = A @ (g * g)
    g_var1 = g2_sum / nbr_cnt - g_mean1 ** 2
    g_var1 = np.clip(g_var1, 0, None)
    g_std1 = np.sqrt(g_var1)

    # Count of neighbors with high gat (> 0.7)
    print("  ... hi-count over neighbors")
    hi_mask = (g > 0.7).astype(np.float32)
    g_hi1 = A @ hi_mask

    # Top-3 mean: hard to do exactly; approximate with top-K-style using degree-weighted percentile
    # Simpler: for each acct, take top-3 of nbr scores (only for low-degree). Skip for high-degree.
    # Actually: this is expensive. Let me skip and just use max.
    g_top3 = g_max1  # placeholder

    print("Computing 2-hop aggregations...")
    # 2-hop sum: A @ (A @ g) — but normalize properly
    A2g_sum = A @ g_sum1
    # 2-hop degree (for normalization)
    A2 = A @ A
    A2_diag = np.asarray(A2.sum(axis=1)).flatten()
    A2_diag = A2_diag.clip(min=1)
    g_mean2 = A2g_sum / A2_diag

    # 2-hop max (approximation using sum of neighbor maxes)
    g_max2 = A @ g_max1 / nbr_cnt

    # 2-hop hi count
    g_hi2 = A @ g_hi1

    # Delta: my own gat - mean of neighbors'
    g_delta = g - g_mean1

    print("Building output DataFrame...")
    out = pd.DataFrame({
        'acct': all_acct,
        'nbr1_gat_mean': g_mean1,
        'nbr1_gat_std': g_std1,
        'nbr1_gat_max': g_max1,
        'nbr1_gat_top3': g_top3,
        'nbr1_gat_hi_cnt': g_hi1.astype(np.float32),
        'nbr1_gat_count': nbr_cnt.astype(np.float32),
        'nbr2_gat_mean': g_mean2,
        'nbr2_gat_max': g_max2,
        'nbr2_gat_hi_cnt': g_hi2.astype(np.float32),
        'nbr1_gat_delta': g_delta,
    })
    print(f"  out: {out.shape}")
    print(out.head())

    # Save standalone, then merge into v10m
    out.to_parquet(ROOT / 'feats_nbr_gat_T121.parquet', index=False)
    print(f"  saved feats_nbr_gat_T121.parquet")

    # Merge into v10m → v11
    print("\nMerging into v10m train...")
    tr10m = pd.read_parquet(ROOT / 'feats_train_v10m.parquet')
    tr11 = tr10m.merge(out, on='acct', how='left')
    for c in NEW_COLS:
        tr11[c] = tr11[c].fillna(0)
    tr11.to_parquet(ROOT / 'feats_train_v11.parquet', index=False)
    print(f"  v11 train: {tr11.shape}")

    print("Merging into v10m test...")
    te10m = pd.read_parquet(ROOT / 'feats_test_v10m.parquet')
    te11 = te10m.merge(out, on='acct', how='left')
    for c in NEW_COLS:
        te11[c] = te11[c].fillna(0)
    te11.to_parquet(ROOT / 'feats_test_v11.parquet', index=False)
    print(f"  v11 test: {te11.shape}")

    extras_path = ROOT / 'feats_train_extra_45_105_v10m.parquet'
    if extras_path.exists():
        ex10m = pd.read_parquet(extras_path)
        ex11 = ex10m.merge(out, on='acct', how='left')
        for c in NEW_COLS:
            ex11[c] = ex11[c].fillna(0)
        ex11.to_parquet(ROOT / 'feats_train_extra_45_105_v11.parquet', index=False)
        print(f"  v11 extras: {ex11.shape}")

    print(f"\nDone in {time.time()-t0:.0f}s")


if __name__ == '__main__':
    main()
