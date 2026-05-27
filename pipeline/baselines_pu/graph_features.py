"""Topological graph features per account (matches friend's hint table).

Features per account:
  out_deg, in_deg
  fan_out_3, fan_out_5, fan_out_10
  fan_in_3, fan_in_5, fan_in_10
  sg_score          = min(in_deg, out_deg)            scatter-gather
  cycle2            count of bidirectional pairs A<->B  (round-tripping)
  triangles         undirected triangle count           (laundering cell)
  cycle3            directed A->B->C->A count           (laundering loop)
  pagerank          power-iteration on row-norm A
  k_core            core number from undirected peeling
  comp_size         size of weakly-connected component

All computed from a single sparse adjacency over the full txn graph
(~1.8M nodes, ~4.4M edges). Counts dedupe multi-edges first, then aggregate.
"""
from __future__ import annotations

from pathlib import Path
import time
import numpy as np
import pandas as pd
import scipy.sparse as sp
from scipy.sparse.csgraph import connected_components

from features import _load_txn, CACHE_DIR

OUT_FILE = CACHE_DIR / "graph_features.parquet"


def _build_adj():
    """Return (acct_index_df, A_dir_count, A_dir_bin, A_un_bin)."""
    txn = _load_txn()[["from_acct", "to_acct"]]
    accts = pd.unique(np.concatenate([txn["from_acct"].values, txn["to_acct"].values]))
    idx = pd.Series(np.arange(len(accts), dtype=np.int32), index=accts)
    src = idx.loc[txn["from_acct"].values].values
    dst = idx.loc[txn["to_acct"].values].values
    data = np.ones(len(src), dtype=np.int32)
    n = len(accts)
    # directed counts (multi-edges summed)
    A_count = sp.csr_matrix((data, (src, dst)), shape=(n, n))
    # directed binary (dedup edges)
    A_dir = (A_count > 0).astype(np.int8)
    # undirected binary
    A_un = A_dir.maximum(A_dir.T).astype(np.int8)
    # remove self-loops for cycle/triangle math
    A_dir.setdiag(0); A_un.setdiag(0)
    A_dir.eliminate_zeros(); A_un.eliminate_zeros()
    return pd.DataFrame({"acct": accts}), A_count, A_dir, A_un


def _degrees(A_dir):
    out_deg = np.asarray(A_dir.sum(axis=1)).ravel().astype(np.int32)
    in_deg = np.asarray(A_dir.sum(axis=0)).ravel().astype(np.int32)
    return out_deg, in_deg


def _cycle2(A_dir):
    """Per-node: number of u such that v->u and u->v."""
    M = A_dir.multiply(A_dir.T)  # bidirectional only
    return np.asarray(M.sum(axis=1)).ravel().astype(np.int32)


def _triangles_undirected(A_un):
    """Per-node: number of undirected triangles containing v.
    triangles[v] = sum_{u in N(v)} |N(u) cap N(v)| / 2 = diag(A_un^3) / 2
    Computed as elementwise diag of A_un @ A_un then * A_un summed.
    """
    A2 = A_un @ A_un  # sparse
    # diag of A2 * A_un = number of triangles * 2 per node
    M = A2.multiply(A_un)
    tri = np.asarray(M.sum(axis=1)).ravel().astype(np.int32) // 2
    return tri


def _cycle3_directed(A_dir):
    """Per-node count of directed 3-cycles A->B->C->A.
    cycle3[v] = sum over (B,C) such that v->B, B->C, C->v.
             = (A^2 * A.T)[v,:].sum()    (elementwise * with A.T)
    """
    A2 = A_dir @ A_dir
    M = A2.multiply(A_dir.T)
    return np.asarray(M.sum(axis=1)).ravel().astype(np.int32)


def _pagerank(A_count, n_iter: int = 30, alpha: float = 0.85):
    """Power iteration with weighted adjacency."""
    n = A_count.shape[0]
    out_w = np.asarray(A_count.sum(axis=1)).ravel().astype(np.float32)
    # row-normalize; dangling nodes get redistribution
    dangling = out_w == 0
    inv = np.zeros_like(out_w)
    inv[~dangling] = 1.0 / out_w[~dangling]
    D_inv = sp.diags(inv)
    P = (D_inv @ A_count).astype(np.float32)
    teleport = np.full(n, 1.0 / n, dtype=np.float32)
    r = teleport.copy()
    for _ in range(n_iter):
        # r_new = alpha * P.T @ r + alpha * (sum r_dangling)/n + (1-alpha)/n
        r_new = alpha * (P.T @ r) + alpha * r[dangling].sum() / n + (1 - alpha) / n
        if np.abs(r_new - r).sum() < 1e-7:
            r = r_new
            break
        r = r_new
    return r.astype(np.float32)


def _kcore_undirected(A_un):
    """Core number per node via bucket-peeling (Batagelj & Zaversnik, O(n+m))."""
    n = A_un.shape[0]
    deg = np.asarray(A_un.sum(axis=1)).ravel().astype(np.int32)
    indptr = A_un.indptr
    indices = A_un.indices

    md = int(deg.max()) if len(deg) else 0
    # bin sort
    bin_ = np.zeros(md + 2, dtype=np.int64)
    for d in deg:
        bin_[d] += 1
    start = 0
    for d in range(md + 2):
        cnt = bin_[d]
        bin_[d] = start
        start += cnt

    pos = np.zeros(n, dtype=np.int64)
    vert = np.zeros(n, dtype=np.int64)
    for v in range(n):
        pos[v] = bin_[deg[v]]
        vert[pos[v]] = v
        bin_[deg[v]] += 1
    for d in range(md, 0, -1):
        bin_[d] = bin_[d - 1]
    bin_[0] = 0

    core = deg.copy()
    for i in range(n):
        v = int(vert[i])
        for j in range(indptr[v], indptr[v + 1]):
            u = int(indices[j])
            if core[u] > core[v]:
                du = core[u]
                pu = pos[u]
                pw = bin_[du]
                w = int(vert[pw])
                if u != w:
                    pos[u] = pw
                    vert[pw] = u
                    pos[w] = pu
                    vert[pu] = w
                bin_[du] += 1
                core[u] -= 1
    return core.astype(np.int32)


def _comp_size(A_un):
    n_comp, labels = connected_components(A_un, directed=False, return_labels=True)
    counts = np.bincount(labels)
    return counts[labels].astype(np.int32)


def build(force: bool = False) -> pd.DataFrame:
    if OUT_FILE.exists() and not force:
        return pd.read_parquet(OUT_FILE)

    t0 = time.time()
    print("[graph] building adjacency...")
    acct_df, A_count, A_dir, A_un = _build_adj()
    print(f"  nodes={A_dir.shape[0]:,} dir_edges={A_dir.nnz:,} un_edges={A_un.nnz:,} ({time.time()-t0:.1f}s)")

    t = time.time(); out_deg, in_deg = _degrees(A_dir); print(f"  degrees ({time.time()-t:.1f}s)")
    t = time.time(); c2 = _cycle2(A_dir); print(f"  cycle2 ({time.time()-t:.1f}s)")
    t = time.time(); tri = _triangles_undirected(A_un); print(f"  triangles ({time.time()-t:.1f}s)")
    t = time.time(); c3 = _cycle3_directed(A_dir); print(f"  cycle3 ({time.time()-t:.1f}s)")
    t = time.time(); pr = _pagerank(A_count); print(f"  pagerank ({time.time()-t:.1f}s)")
    t = time.time(); core = _kcore_undirected(A_un); print(f"  k_core ({time.time()-t:.1f}s)")
    t = time.time(); cs = _comp_size(A_un); print(f"  comp_size ({time.time()-t:.1f}s)")

    sg = np.minimum(out_deg, in_deg).astype(np.int32)

    out = pd.DataFrame({
        "acct": acct_df["acct"].values,
        "out_deg": out_deg,
        "in_deg": in_deg,
        "fan_out_3": (out_deg > 3).astype(np.int8),
        "fan_out_5": (out_deg > 5).astype(np.int8),
        "fan_out_10": (out_deg > 10).astype(np.int8),
        "fan_in_3": (in_deg > 3).astype(np.int8),
        "fan_in_5": (in_deg > 5).astype(np.int8),
        "fan_in_10": (in_deg > 10).astype(np.int8),
        "sg_score": sg,
        "cycle2": c2,
        "triangles": tri,
        "cycle3": c3,
        "pagerank": pr,
        "k_core": core,
        "comp_size": cs,
    })
    out.to_parquet(OUT_FILE, index=False)
    print(f"[graph] saved {OUT_FILE}  shape={out.shape}  total {time.time()-t0:.1f}s")
    return out


if __name__ == "__main__":
    df = build(force=True)
    print(df.head())
    print(df.describe().T[["min", "mean", "max"]])
