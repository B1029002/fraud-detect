"""V4 features: v3 base + PPR + triangles + k-core + recent windows + velocity-accel."""
import numpy as np
import pandas as pd
import scipy.sparse as sp
from pathlib import Path
from features_v3 import (
    _agg, _temporal, _channel, _counterparty, _fan_fast, _hop1_alert,
    DATA_DIR, TXN_FILE, ALERT_FILE, PREDICT_FILE,
)

ROOT = Path(__file__).resolve().parent


def counterparty_risk_propagation(df, alert_known, n_iter=6, alpha=0.2):
    all_acct = pd.unique(pd.concat([df['from_acct'], df['to_acct']], ignore_index=True))
    acct2id = {a: i for i, a in enumerate(all_acct)}
    n = len(all_acct)
    src = df['from_acct'].map(acct2id).values
    dst = df['to_acct'].map(acct2id).values
    w = np.log1p(df['txn_amt'].values).astype(np.float32) + 1e-3
    A_out = sp.csr_matrix((w, (src, dst)), shape=(n, n))
    A_in = A_out.T.tocsr()
    row_sum_out = np.asarray(A_out.sum(axis=1)).flatten() + 1e-9
    A_out_norm = sp.diags(1.0 / row_sum_out) @ A_out
    row_sum_in = np.asarray(A_in.sum(axis=1)).flatten() + 1e-9
    A_in_norm = sp.diags(1.0 / row_sum_in) @ A_in

    seed = np.zeros(n, dtype=np.float32)
    for a in alert_known:
        if a in acct2id:
            seed[acct2id[a]] = 1.0
    if seed.sum() == 0:
        return None

    r_in = seed.copy()
    for _ in range(n_iter):
        r_in = alpha * seed + (1 - alpha) * (A_out_norm.T @ r_in)
    r_out = seed.copy()
    for _ in range(n_iter):
        r_out = alpha * seed + (1 - alpha) * (A_in_norm.T @ r_out)

    return pd.DataFrame({
        'acct': all_acct,
        'risk_in': r_in.astype(np.float32),
        'risk_out': r_out.astype(np.float32),
        'risk_max': np.maximum(r_in, r_out).astype(np.float32),
        'risk_log_in': np.log1p(r_in * 1000).astype(np.float32),
        'risk_log_out': np.log1p(r_out * 1000).astype(np.float32),
    })


def triangle_count(df):
    all_acct = pd.unique(pd.concat([df['from_acct'], df['to_acct']], ignore_index=True))
    acct2id = {a: i for i, a in enumerate(all_acct)}
    n = len(all_acct)
    src = df['from_acct'].map(acct2id).values
    dst = df['to_acct'].map(acct2id).values
    rows = np.concatenate([src, dst])
    cols = np.concatenate([dst, src])
    A = sp.coo_matrix((np.ones(len(rows), dtype=np.int8), (rows, cols)), shape=(n, n)).tocsr()
    A.data = np.ones_like(A.data)
    A2 = A @ A
    A2 = A2.multiply(A)
    tri = np.asarray(A2.sum(axis=1)).flatten() // 2
    return pd.DataFrame({'acct': all_acct, 'triangles': tri.astype(np.int32)})


def k_core_via_nx(df):
    import networkx as nx
    G = nx.from_pandas_edgelist(df.drop_duplicates(['from_acct', 'to_acct']),
                                 'from_acct', 'to_acct', create_using=nx.Graph)
    G.remove_edges_from(nx.selfloop_edges(G))
    core = nx.core_number(G)
    return pd.DataFrame({'acct': list(core.keys()), 'kcore': list(core.values())})


def recent_window_features(df, T_cut, windows=(7, 30, 60)):
    blocks = []
    for W in windows:
        dfW = df[df['txn_date'] > T_cut - W].copy()
        if len(dfW) == 0:
            continue
        s = _agg(dfW, 'from_acct', f'send_W{W}'); s.index.name = 'acct'; blocks.append(s)
        r = _agg(dfW, 'to_acct', f'recv_W{W}'); r.index.name = 'acct'; blocks.append(r)
    return blocks


def add_graph_features_2hop(df_txn, df_alert, T_cut):
    """2-hop alert rate, eigenvector centrality, clustering coefficient, 2-hop degree."""
    df = df_txn[df_txn['txn_date'] <= T_cut].copy()
    all_acct = pd.unique(pd.concat([df['from_acct'], df['to_acct']], ignore_index=True))
    acct2id = {a: i for i, a in enumerate(all_acct)}
    n = len(all_acct)
    src = df['from_acct'].map(acct2id).values
    dst = df['to_acct'].map(acct2id).values

    rows = np.concatenate([src, dst])
    cols = np.concatenate([dst, src])
    A = sp.coo_matrix((np.ones(len(rows), dtype=np.float32), (rows, cols)), shape=(n, n)).tocsr()
    A.data = np.ones_like(A.data); A.eliminate_zeros()

    deg = np.asarray(A.sum(axis=1)).flatten()

    # clustering coefficient
    A2 = A @ A
    A2.eliminate_zeros()
    tri_sum = np.asarray((A2.multiply(A)).sum(axis=1)).flatten()
    triangles_per_node = tri_sum / 2
    poss = np.maximum(deg * (deg - 1) / 2, 1)
    clustering = triangles_per_node / poss

    # 2-hop degree
    A2_bin = A @ A
    A2_bin.data = np.ones_like(A2_bin.data, dtype=np.float32)
    A2_bin.eliminate_zeros()
    deg_2hop = np.asarray(A2_bin.sum(axis=1)).flatten()

    # eigenvector centrality
    v = np.ones(n, dtype=np.float32) / np.sqrt(n)
    for _ in range(30):
        v = A @ v
        norm = np.linalg.norm(v)
        if norm > 0:
            v = v / norm
    eig_cent = np.abs(v)

    # 2-hop alert proximity
    alert_known = set(df_alert[df_alert['event_date'] <= T_cut]['acct'])
    is_alert_vec = np.zeros(n, dtype=np.float32)
    for a in alert_known:
        if a in acct2id:
            is_alert_vec[acct2id[a]] = 1.0
    nbr_alert_cnt = A @ is_alert_vec
    nbr_alert_2hop = A @ nbr_alert_cnt
    nbr_alert_rate = nbr_alert_cnt / np.maximum(deg, 1)
    nbr_alert_rate_2hop = nbr_alert_2hop / np.maximum(deg_2hop, 1)

    return pd.DataFrame({
        'acct': all_acct,
        'clustering': clustering.astype(np.float32),
        'deg_2hop': deg_2hop.astype(np.float32),
        'log_deg_2hop': np.log1p(deg_2hop).astype(np.float32),
        'eig_cent': eig_cent.astype(np.float32),
        'log_eig_cent': np.log1p(eig_cent * 1e6).astype(np.float32),
        'nbr_alert_cnt': nbr_alert_cnt.astype(np.float32),
        'nbr_alert_2hop': nbr_alert_2hop.astype(np.float32),
        'nbr_alert_rate': nbr_alert_rate.astype(np.float32),
        'nbr_alert_rate_2hop': nbr_alert_rate_2hop.astype(np.float32),
    })


def add_accel_features(df):
    df = df.copy()
    eps = 1.0
    if 'send_W7_cnt' in df and 'send_W30_cnt' in df:
        df['send_W7_W30_accel'] = df['send_W7_cnt'] / (df['send_W30_cnt'] + eps)
        df['send_W7_full_accel'] = df['send_W7_cnt'] / (df['send_cnt'] + eps)
        df['send_old_activity'] = (df['send_W30_cnt'] - df['send_W7_cnt']).clip(lower=0)
        df['send_burst_ratio'] = df['send_W7_cnt'] / (df['send_old_activity'] / 23 * 7 + eps)
    if 'recv_W7_cnt' in df and 'recv_W30_cnt' in df:
        df['recv_W7_W30_accel'] = df['recv_W7_cnt'] / (df['recv_W30_cnt'] + eps)
        df['recv_W7_full_accel'] = df['recv_W7_cnt'] / (df['recv_cnt'] + eps)
        df['recv_old_activity'] = (df['recv_W30_cnt'] - df['recv_W7_cnt']).clip(lower=0)
        df['recv_burst_ratio'] = df['recv_W7_cnt'] / (df['recv_old_activity'] / 23 * 7 + eps)
    if 'send_W7_sum' in df and 'send_W30_sum' in df:
        df['send_W7_W30_amt_accel'] = df['send_W7_sum'] / (df['send_W30_sum'] + eps)
        df['send_W7_full_amt_accel'] = df['send_W7_sum'] / (df['send_sum'] + eps)
    if 'recv_W7_sum' in df and 'recv_W30_sum' in df:
        df['recv_W7_W30_amt_accel'] = df['recv_W7_sum'] / (df['recv_W30_sum'] + eps)
        df['recv_W7_full_amt_accel'] = df['recv_W7_sum'] / (df['recv_sum'] + eps)
    if 'send_W7_cnt' in df and 'send_cnt' in df:
        df['send_dormant_wakeup'] = ((df['send_W7_cnt'] >= 1) & ((df['send_cnt'] - df['send_W7_cnt']) <= 1)).astype(np.int8)
        df['send_W7_dominance'] = df['send_W7_cnt'] / (df['send_cnt'] + eps)
    if 'recv_W7_cnt' in df and 'recv_cnt' in df:
        df['recv_dormant_wakeup'] = ((df['recv_W7_cnt'] >= 1) & ((df['recv_cnt'] - df['recv_W7_cnt']) <= 1)).astype(np.int8)
        df['recv_W7_dominance'] = df['recv_W7_cnt'] / (df['recv_cnt'] + eps)
    if 'send_last_date' in df and 'T_cut' in df:
        df['send_dormancy_v2'] = df['T_cut'] - df['send_last_date']
        df['send_dormancy_log'] = np.log1p(df['send_dormancy_v2'].clip(lower=0))
    if 'recv_last_date' in df and 'T_cut' in df:
        df['recv_dormancy_v2'] = df['T_cut'] - df['recv_last_date']
        df['recv_dormancy_log'] = np.log1p(df['recv_dormancy_v2'].clip(lower=0))
    if 'send_W30_cnt' in df and 'send_cnt' in df:
        df['send_recency_concentration'] = df['send_W30_cnt'] / (df['send_cnt'] + eps)
    if 'recv_W30_cnt' in df and 'recv_cnt' in df:
        df['recv_recency_concentration'] = df['recv_W30_cnt'] / (df['recv_cnt'] + eps)
    return df


def build_snapshot_v4(df_txn, df_alert, T_cut):
    df = df_txn[df_txn['txn_date'] <= T_cut].copy()
    alert_known = set(df_alert[df_alert['event_date'] <= T_cut]['acct'])
    print(f'[T={T_cut}] txns={len(df)}, alerts_known={len(alert_known)}')

    blocks = []
    s = _agg(df, 'from_acct', 'send'); s.index.name = 'acct'; blocks.append(s)
    r = _agg(df, 'to_acct', 'recv'); r.index.name = 'acct'; blocks.append(r)
    ts = _temporal(df, 'from_acct', 'send', T_cut); ts.index.name = 'acct'; blocks.append(ts)
    tr = _temporal(df, 'to_acct', 'recv', T_cut); tr.index.name = 'acct'; blocks.append(tr)
    cs = _channel(df, 'from_acct', 'send'); cs.index.name = 'acct'; blocks.append(cs)
    cr = _channel(df, 'to_acct', 'recv'); cr.index.name = 'acct'; blocks.append(cr)
    blocks.append(_counterparty(df))
    blocks.append(_fan_fast(df))
    if alert_known:
        blocks.append(_hop1_alert(df, alert_known))

    print('  recent windows...')
    blocks.extend(recent_window_features(df, T_cut))

    print('  PPR risk propagation...')
    if alert_known:
        risk_df = counterparty_risk_propagation(df, alert_known, n_iter=6, alpha=0.2)
        if risk_df is not None:
            blocks.append(risk_df.set_index('acct'))

    print('  triangles...')
    blocks.append(triangle_count(df).set_index('acct'))

    print('  k-core...')
    blocks.append(k_core_via_nx(df).set_index('acct'))

    print('  2-hop graph features (clustering, eig, 2-hop alert)...')
    blocks.append(add_graph_features_2hop(df_txn, df_alert, T_cut).set_index('acct'))

    # is_esun
    ft = df_txn[['from_acct', 'from_acct_type']].rename(columns={'from_acct': 'acct', 'from_acct_type': 't'})
    tt = df_txn[['to_acct', 'to_acct_type']].rename(columns={'to_acct': 'acct', 'to_acct_type': 't'})
    at = pd.concat([ft, tt]).drop_duplicates('acct').set_index('acct')
    at['is_esun'] = (at['t'].astype(str) == '1').astype(int)
    blocks.append(at[['is_esun']])

    feats = pd.concat(blocks, axis=1).fillna(0).reset_index().rename(columns={'index': 'acct'})
    feats['T_cut'] = T_cut
    if 'recv_sum' in feats and 'send_sum' in feats:
        feats['net_amt'] = feats['recv_sum'] - feats['send_sum']
        feats['flow_ratio'] = feats['recv_sum'] / (feats['send_sum'] + 1)
    # add acceleration features
    feats = add_accel_features(feats)
    return feats


def build_multi_snapshot(df_txn, df_alert, df_test,
                         train_T_list=(60, 75, 91),
                         label_window=30, T_test=121):
    test_acct = set(df_test['acct'])
    train_dfs = []
    for T in train_T_list:
        print(f'\n=== TRAIN @ T={T} ===')
        feats = build_snapshot_v4(df_txn, df_alert, T)
        alert_at_T = set(df_alert[df_alert['event_date'] <= T]['acct'])
        train_mask = (feats['is_esun'] == 1) & (~feats['acct'].isin(test_acct)) & (~feats['acct'].isin(alert_at_T))
        feats_t = feats[train_mask].reset_index(drop=True)
        pos = set(df_alert[(df_alert['event_date'] > T) & (df_alert['event_date'] <= T + label_window)]['acct'])
        feats_t['__y__'] = feats_t['acct'].isin(pos).astype(int)
        print(f'  T={T}: train rows={len(feats_t)}, pos={int(feats_t["__y__"].sum())}')
        train_dfs.append(feats_t)
    train_all = pd.concat(train_dfs, ignore_index=True)
    print(f'\n[Multi-snap] total train rows={len(train_all)}, total pos={int(train_all["__y__"].sum())}')

    print(f'\n=== TEST @ T={T_test} ===')
    feats_test = build_snapshot_v4(df_txn, df_alert, T_test)
    feats_test = df_test[['acct']].merge(feats_test, on='acct', how='left').fillna(0)
    return train_all, feats_test


if __name__ == '__main__':
    df_txn = pd.read_csv(TXN_FILE)
    df_alert = pd.read_csv(ALERT_FILE)
    df_test = pd.read_csv(PREDICT_FILE)
    train, test = build_multi_snapshot(df_txn, df_alert, df_test,
                                        train_T_list=(60, 75, 91),
                                        label_window=30, T_test=121)
    train.to_parquet(ROOT / 'feats_train_v4.parquet', index=False)
    test.to_parquet(ROOT / 'feats_test_v4.parquet', index=False)
    print(f'\nsaved train={train.shape}, test={test.shape}')
