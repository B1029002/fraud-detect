"""V8 topology features: 6 missing features per friend's hint table.

Adds at each T_cut in {60, 75, 91, 121}:
  - sg_score        = min(out_deg, in_deg)
  - fan_out_3/5/10  = (out_deg >= K) binary indicators
  - fan_in_3/5/10   = (in_deg >= K)
  - cycle2          = # of bidirectional partners (A<->B)
  - cycle3_dir      = # of directed 3-cycles (A->B->C->A) through this node
  - pagerank        = standard PageRank (uniform teleport, no alert seed)
  - comp_size       = size of weakly-connected component

Merges into existing v5 parquet -> writes feats_train_v8.parquet, feats_test_v8.parquet.
"""
import time
import numpy as np
import pandas as pd
import scipy.sparse as sp
from scipy.sparse.csgraph import connected_components
from pathlib import Path

ROOT = Path(__file__).resolve().parent
DATA = Path('/home/railohail/esun-ai-competition-2025-tutorial/V3.1/初賽資料')
TXN_FILE = DATA / 'acct_transaction.csv'

NEW_COLS = [
    'sg_score',
    'fan_out_3', 'fan_out_5', 'fan_out_10',
    'fan_in_3', 'fan_in_5', 'fan_in_10',
    'cycle2', 'cycle3_dir', 'pagerank_u', 'comp_size',
]


def topo_features_at_T(txn, T):
    """Compute 11 topology features for all accts at snapshot T_cut=T."""
    df = txn[txn['txn_date'] <= T]
    print(f"  T={T}: filtered txns={len(df)}")

    # Drop self-loops for topology
    df = df[df['from_acct'] != df['to_acct']]

    # Deduplicate edges (binary directed adjacency)
    edges = df[['from_acct', 'to_acct']].drop_duplicates()
    all_acct = pd.unique(pd.concat([edges['from_acct'], edges['to_acct']], ignore_index=True))
    acct2id = pd.Series(np.arange(len(all_acct), dtype=np.int64), index=all_acct)
    n = len(all_acct)
    src = acct2id.loc[edges['from_acct'].values].values
    dst = acct2id.loc[edges['to_acct'].values].values
    print(f"  T={T}: nodes={n} unique-edges={len(edges)}")

    # Directed binary adjacency: A_dir[i,j]=1 if i sent to j (any txn)
    A = sp.csr_matrix((np.ones(len(src), dtype=np.float32), (src, dst)), shape=(n, n))
    A.data = np.ones_like(A.data); A.eliminate_zeros()

    # 1) Degrees (unique counterparties)
    out_deg = np.asarray(A.sum(axis=1)).flatten()
    in_deg = np.asarray(A.sum(axis=0)).flatten()

    # 2) sg_score = min(out, in)
    sg_score = np.minimum(out_deg, in_deg)

    # 3) fan thresholds
    fan_out_3 = (out_deg >= 3).astype(np.int8)
    fan_out_5 = (out_deg >= 5).astype(np.int8)
    fan_out_10 = (out_deg >= 10).astype(np.int8)
    fan_in_3 = (in_deg >= 3).astype(np.int8)
    fan_in_5 = (in_deg >= 5).astype(np.int8)
    fan_in_10 = (in_deg >= 10).astype(np.int8)

    # 4) cycle2 = # bidirectional partners (A & A.T element-wise)
    t0 = time.time()
    bi = A.multiply(A.T)
    cycle2 = np.asarray(bi.sum(axis=1)).flatten()
    print(f"    cycle2 in {time.time()-t0:.1f}s")

    # 5) cycle3_dir = diag(A @ A @ A) for directed adjacency
    t0 = time.time()
    A2 = A @ A
    A2.eliminate_zeros()
    # For each node i, cycle3[i] = sum_jk A[i,j]*A[j,k]*A[k,i] = (A2 .* A.T) row-sum
    cycle3_dir = np.asarray(A2.multiply(A.T).sum(axis=1)).flatten()
    print(f"    cycle3_dir in {time.time()-t0:.1f}s, A2_nnz={A2.nnz}")

    # 6) Plain PageRank (uniform teleport)
    t0 = time.time()
    d = 0.85
    row_sum = np.asarray(A.sum(axis=1)).flatten()
    # Handle dangling nodes (out_deg=0): redistribute uniformly
    dangling = row_sum == 0
    row_sum_safe = np.where(dangling, 1.0, row_sum)
    A_norm = sp.diags(1.0 / row_sum_safe) @ A  # row-stochastic where possible
    r = np.full(n, 1.0 / n, dtype=np.float32)
    for _ in range(25):
        rank_from_dangling = (r * dangling).sum() / n
        r = (1 - d) / n + d * (A_norm.T @ r + rank_from_dangling)
    pagerank_u = r
    print(f"    pagerank in {time.time()-t0:.1f}s")

    # 7) Weakly connected component size
    t0 = time.time()
    n_comp, labels = connected_components(A, directed=True, connection='weak')
    comp_sizes = np.bincount(labels)
    comp_size = comp_sizes[labels].astype(np.int32)
    print(f"    comp ({n_comp} components) in {time.time()-t0:.1f}s")

    return pd.DataFrame({
        'acct': all_acct,
        'sg_score': sg_score.astype(np.float32),
        'fan_out_3': fan_out_3, 'fan_out_5': fan_out_5, 'fan_out_10': fan_out_10,
        'fan_in_3': fan_in_3, 'fan_in_5': fan_in_5, 'fan_in_10': fan_in_10,
        'cycle2': cycle2.astype(np.float32),
        'cycle3_dir': cycle3_dir.astype(np.float32),
        'pagerank_u': pagerank_u.astype(np.float32),
        'comp_size': comp_size,
    })


def main():
    t0 = time.time()
    print("Loading txn...")
    txn = pd.read_csv(TXN_FILE)
    print(f"  txns: {len(txn)}")

    print("\n=== Compute features per snapshot ===")
    snapshots = {}
    for T in [60, 75, 91, 121]:
        print(f"\nT={T}")
        snapshots[T] = topo_features_at_T(txn, T)

    print("\n=== Merge into train v5 ===")
    train_v5 = pd.read_parquet(ROOT / 'feats_train_v5.parquet')
    print(f"train_v5: {train_v5.shape}, T_cut values: {sorted(train_v5['T_cut'].unique())}")
    train_v8_parts = []
    for T in [60, 75, 91]:
        sub = train_v5[train_v5['T_cut'] == T]
        topo = snapshots[T]
        merged = sub.merge(topo, on='acct', how='left')
        # Fill missing (accts not in this snapshot's txns) with 0
        for c in NEW_COLS:
            merged[c] = merged[c].fillna(0)
        train_v8_parts.append(merged)
        print(f"  T={T}: {sub.shape} -> {merged.shape}")
    train_v8 = pd.concat(train_v8_parts, ignore_index=True)
    print(f"train_v8: {train_v8.shape}")
    train_v8.to_parquet(ROOT / 'feats_train_v8.parquet', index=False)

    print("\n=== Merge into train extra (T=45, T=105) ===")
    try:
        train_extra = pd.read_parquet(ROOT / 'feats_train_extra_45_105.parquet')
        # extra snapshots: T=45 and T=105 - compute them too
        for T in [45, 105]:
            print(f"  Computing extra T={T}...")
            snapshots[T] = topo_features_at_T(txn, T)
        extra_parts = []
        for T in [45, 105]:
            sub = train_extra[train_extra['T_cut'] == T]
            topo = snapshots[T]
            merged = sub.merge(topo, on='acct', how='left')
            for c in NEW_COLS:
                merged[c] = merged[c].fillna(0)
            extra_parts.append(merged)
            print(f"  extra T={T}: {sub.shape} -> {merged.shape}")
        train_extra_v8 = pd.concat(extra_parts, ignore_index=True)
        train_extra_v8.to_parquet(ROOT / 'feats_train_extra_45_105_v8.parquet', index=False)
        print(f"  train_extra_v8: {train_extra_v8.shape}")
    except FileNotFoundError:
        print("  no extra snapshots file, skipping")

    print("\n=== Merge into test v5 ===")
    test_v5 = pd.read_parquet(ROOT / 'feats_test_v5.parquet')
    print(f"test_v5: {test_v5.shape}")
    topo_121 = snapshots[121]
    test_v8 = test_v5.merge(topo_121, on='acct', how='left')
    for c in NEW_COLS:
        test_v8[c] = test_v8[c].fillna(0)
    print(f"test_v8: {test_v8.shape}")
    test_v8.to_parquet(ROOT / 'feats_test_v8.parquet', index=False)

    print(f"\nDone in {time.time()-t0:.0f}s")


if __name__ == '__main__':
    main()
