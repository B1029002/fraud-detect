"""Expanded neighbor-aggregated features.

For each account, aggregate features over:
  - 1-hop in-neighbors / out-neighbors
  - 2-hop in / out
  - 3-hop in / out
With aggregations: mean, max, std, sum (per feature).

Implementation uses sparse matrix multiplication:
  - row-normalized for mean: P @ X
  - element-wise max via repeated multiplication is hard, approximate with
    "binary times feature max" idea: pick top-k neighbor features by amount weight
For simplicity here, compute:
  - mean (row-normalized adj @ X)
  - sum  (adj @ X)
  - "second moment" via (adj @ X^2) so we can derive std = sqrt(E[X^2] - E[X]^2)
We also add weight-normalized aggregations (by amount, not count).
"""
from __future__ import annotations

from pathlib import Path
import time
import numpy as np
import pandas as pd
import scipy.sparse as sp

from features import _load_txn, CACHE_DIR, build_account_features, build_cross_group_features
from graph_features import build as build_graph_features
from temporal_features import build as build_temporal_features
from passthrough_features import build as build_passthrough_features

OUT_FILE = CACHE_DIR / "neighbor_features_v2.parquet"

# features to aggregate over neighbors
AGG_COLS = [
    "f_txn_cnt", "t_txn_cnt", "f_amt_sum", "t_amt_sum", "f_amt_mean", "t_amt_mean",
    "out_deg", "in_deg", "sg_score", "cycle2", "triangles", "cycle3",
    "pagerank", "k_core",
    "f_n_active_days", "t_n_active_days", "f_active_span", "t_active_span",
    "pass_through_rate", "net_retention", "first_in_to_first_out",
    "account_freshness", "pt_same_day_pairs", "pt_amt_match_loose_pairs",
]


def build(force: bool = False) -> pd.DataFrame:
    if OUT_FILE.exists() and not force:
        return pd.read_parquet(OUT_FILE)
    t0 = time.time()

    base = build_account_features()
    cross = build_cross_group_features()
    gfeat = build_graph_features().drop(columns=["comp_size"], errors="ignore")
    tfeat = build_temporal_features()
    ptfeat = build_passthrough_features()
    feats = (base.merge(cross, on="acct", how="left")
                 .merge(gfeat, on="acct", how="left")
                 .merge(tfeat, on="acct", how="left")
                 .merge(ptfeat, on="acct", how="left")
                 .fillna(0.0))
    feats = feats.set_index("acct")

    txn = _load_txn()[["from_acct", "to_acct", "txn_amt"]]
    accts = pd.unique(np.concatenate([txn["from_acct"].values, txn["to_acct"].values]))
    idx = pd.Series(np.arange(len(accts), dtype=np.int32), index=accts)
    src = idx.loc[txn["from_acct"].values].values
    dst = idx.loc[txn["to_acct"].values].values
    n = len(accts)
    A_count = sp.csr_matrix((np.ones(len(src), dtype=np.float32), (src, dst)), shape=(n, n))

    # row-normalized P_out (out-neighbor weights from v)
    out_w = np.asarray(A_count.sum(axis=1)).ravel().astype(np.float32)
    inv_out = np.zeros_like(out_w); inv_out[out_w > 0] = 1.0 / out_w[out_w > 0]
    P_out = sp.diags(inv_out) @ A_count        # P_out @ X gives mean over out-nbrs
    # col-normalized to get in-neighbor weights to v
    in_w = np.asarray(A_count.sum(axis=0)).ravel().astype(np.float32)
    inv_in = np.zeros_like(in_w); inv_in[in_w > 0] = 1.0 / in_w[in_w > 0]
    P_in = (A_count @ sp.diags(inv_in)).T

    feat_mat = feats.reindex(accts)[AGG_COLS].fillna(0.0).values.astype(np.float32)
    print(f"[nbr_v2] nodes={n:,} edges={A_count.nnz:,} agg_cols={len(AGG_COLS)}")

    def hop_agg(P, X, name):
        mean = (P @ X).astype(np.float32)
        sq = (P @ (X * X)).astype(np.float32)
        var = np.clip(sq - mean * mean, 0.0, None)
        std = np.sqrt(var).astype(np.float32)
        return mean, std

    cols = []
    blocks = []
    t = time.time()
    # 1-hop
    in_m1, in_s1 = hop_agg(P_in, feat_mat, "in1")
    out_m1, out_s1 = hop_agg(P_out, feat_mat, "out1")
    print(f"  1-hop ({time.time()-t:.1f}s)")
    cols += [f"nbr_in_mean_{c}" for c in AGG_COLS] + [f"nbr_in_std_{c}" for c in AGG_COLS]
    cols += [f"nbr_out_mean_{c}" for c in AGG_COLS] + [f"nbr_out_std_{c}" for c in AGG_COLS]
    blocks += [in_m1, in_s1, out_m1, out_s1]

    # 2-hop
    t = time.time()
    in_m2, in_s2 = hop_agg(P_in, in_m1, "in2")
    out_m2, out_s2 = hop_agg(P_out, out_m1, "out2")
    print(f"  2-hop ({time.time()-t:.1f}s)")
    cols += [f"nbr_in2_mean_{c}" for c in AGG_COLS] + [f"nbr_in2_std_{c}" for c in AGG_COLS]
    cols += [f"nbr_out2_mean_{c}" for c in AGG_COLS] + [f"nbr_out2_std_{c}" for c in AGG_COLS]
    blocks += [in_m2, in_s2, out_m2, out_s2]

    # 3-hop (only mean to keep total dim manageable)
    t = time.time()
    in_m3 = (P_in @ in_m2).astype(np.float32)
    out_m3 = (P_out @ out_m2).astype(np.float32)
    print(f"  3-hop ({time.time()-t:.1f}s)")
    cols += [f"nbr_in3_mean_{c}" for c in AGG_COLS]
    cols += [f"nbr_out3_mean_{c}" for c in AGG_COLS]
    blocks += [in_m3, out_m3]

    X_out = np.concatenate(blocks, axis=1)
    out_df = pd.DataFrame(X_out, columns=cols)
    out_df["acct"] = accts
    out_df = out_df[["acct"] + cols]
    out_df.to_parquet(OUT_FILE, index=False)
    print(f"[nbr_v2] saved {OUT_FILE}  shape={out_df.shape}  total {time.time()-t0:.1f}s")
    return out_df


if __name__ == "__main__":
    df = build(force=True)
    print(df.shape)
