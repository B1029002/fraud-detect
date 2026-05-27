"""V9 behavioral features: previously-unused raw signals + pass-through pairs.

Adds at each T_cut in {45, 60, 75, 91, 105, 121}:

GROUP A — acct_type usage (was completely unused):
  send_to_type1_ratio, send_to_type2_ratio
  recv_from_type1_ratio, recv_from_type2_ratio

GROUP B — self-txn flag (was completely unused, ~146K txns):
  n_self_send, n_self_recv, self_send_ratio, self_recv_ratio

GROUP C — rapid burst (5-min granularity since txn_time has 5-min resolution):
  min_iat_sec (min inter-arrival time across all my txns, in seconds)
  n_burst_5min (count of own-txn pairs <= 300 sec apart)
  n_burst_30min (count <= 1800 sec apart)

GROUP D — structuring (just-below threshold amounts):
  n_struct_50k_send/recv, n_struct_100k_send/recv, n_struct_500k_send/recv
  (txns in [thresh*0.99, thresh))

GROUP E — pass-through pairs (in-amount ≈ out-amount within W days):
  pt_cnt_1d, pt_cnt_3d, pt_cnt_7d
  pt_amt_1d, pt_amt_3d, pt_amt_7d
  pt_age_min, pt_age_mean   (days between matched in and out)
  pt_ratio  (matched-in amount / total received)

GROUP F — account freshness:
  first_txn_date_uni (min of send_first and recv_first)
  is_new_acct (binary: first_txn_date > T - 14)
  days_since_first
"""
import time
import numpy as np
import pandas as pd
from pathlib import Path

ROOT = Path(__file__).resolve().parent
DATA = Path('/home/railohail/esun-ai-competition-2025-tutorial/V3.1/初賽資料')
TXN_FILE = DATA / 'acct_transaction.csv'

NEW_COLS = [
    'send_to_type1_ratio', 'send_to_type2_ratio',
    'recv_from_type1_ratio', 'recv_from_type2_ratio',
    'n_self_send', 'n_self_recv', 'self_send_ratio', 'self_recv_ratio',
    'min_iat_sec', 'n_burst_5min', 'n_burst_30min',
    'n_struct_50k_send', 'n_struct_50k_recv',
    'n_struct_100k_send', 'n_struct_100k_recv',
    'n_struct_500k_send', 'n_struct_500k_recv',
    'pt_cnt_1d', 'pt_cnt_3d', 'pt_cnt_7d',
    'pt_amt_1d', 'pt_amt_3d', 'pt_amt_7d',
    'pt_age_min', 'pt_age_mean', 'pt_ratio',
    'first_txn_date_uni', 'is_new_acct', 'days_since_first',
]


def _ratio_features(txn, T):
    """Group A: acct_type usage."""
    # acct_type values are {1, 2}
    out_total = txn.groupby('from_acct').size().rename('send_total')
    out_type2 = txn[txn['to_acct_type'] == 2].groupby('from_acct').size().rename('send_to_t2')
    in_total = txn.groupby('to_acct').size().rename('recv_total')
    in_type1 = txn[txn['from_acct_type'] == 1].groupby('to_acct').size().rename('recv_from_t1')

    df = pd.concat([out_total, out_type2, in_total, in_type1], axis=1).fillna(0)
    df.index.name = 'acct'
    df = df.reset_index()
    df['send_to_type2_ratio'] = df['send_to_t2'] / df['send_total'].clip(lower=1)
    df['send_to_type1_ratio'] = 1 - df['send_to_type2_ratio']
    df.loc[df['send_total'] == 0, ['send_to_type1_ratio', 'send_to_type2_ratio']] = 0
    df['recv_from_type1_ratio'] = df['recv_from_t1'] / df['recv_total'].clip(lower=1)
    df['recv_from_type2_ratio'] = 1 - df['recv_from_type1_ratio']
    df.loc[df['recv_total'] == 0, ['recv_from_type1_ratio', 'recv_from_type2_ratio']] = 0
    return df[['acct', 'send_to_type1_ratio', 'send_to_type2_ratio',
               'recv_from_type1_ratio', 'recv_from_type2_ratio']]


def _self_txn_features(txn):
    """Group B: self_txn flag features."""
    is_y = txn['is_self_txn'] == 'Y'
    self_send = txn[is_y].groupby('from_acct').size().rename('n_self_send')
    self_recv = txn[is_y].groupby('to_acct').size().rename('n_self_recv')
    total_send = txn.groupby('from_acct').size().rename('total_send')
    total_recv = txn.groupby('to_acct').size().rename('total_recv')
    df = pd.concat([self_send, self_recv, total_send, total_recv], axis=1).fillna(0)
    df.index.name = 'acct'; df = df.reset_index()
    df['self_send_ratio'] = df['n_self_send'] / df['total_send'].clip(lower=1)
    df['self_recv_ratio'] = df['n_self_recv'] / df['total_recv'].clip(lower=1)
    return df[['acct', 'n_self_send', 'n_self_recv', 'self_send_ratio', 'self_recv_ratio']]


def _burst_features(txn):
    """Group C: rapid-fire burst patterns."""
    # Parse txn_time to seconds-of-day, then compute absolute timestamp = date*86400 + time_sec
    t = txn.copy()
    time_parts = t['txn_time'].str.split(':', expand=True).astype(int)
    t['time_sec'] = time_parts[0] * 3600 + time_parts[1] * 60 + time_parts[2]
    t['abs_sec'] = t['txn_date'].astype(np.int64) * 86400 + t['time_sec']

    # For each acct (as sender OR receiver), compute consecutive deltas
    rows = pd.concat([
        t[['from_acct', 'abs_sec']].rename(columns={'from_acct': 'acct'}),
        t[['to_acct', 'abs_sec']].rename(columns={'to_acct': 'acct'}),
    ], ignore_index=True)
    rows = rows.sort_values(['acct', 'abs_sec'])
    rows['delta'] = rows.groupby('acct')['abs_sec'].diff()

    # Aggregate per acct
    valid = rows.dropna(subset=['delta'])
    agg = valid.groupby('acct').agg(
        min_iat_sec=('delta', 'min'),
        n_burst_5min=('delta', lambda x: (x <= 300).sum()),
        n_burst_30min=('delta', lambda x: (x <= 1800).sum()),
    ).reset_index()
    return agg


def _structuring_features(txn):
    """Group D: just-below-threshold amount counts."""
    rows = {'acct': []}
    parts = []
    for thresh, name in [(50000, '50k'), (100000, '100k'), (500000, '500k')]:
        lower = int(thresh * 0.99)
        sub = txn[(txn['txn_amt'] >= lower) & (txn['txn_amt'] < thresh)]
        s_send = sub.groupby('from_acct').size().rename(f'n_struct_{name}_send')
        s_recv = sub.groupby('to_acct').size().rename(f'n_struct_{name}_recv')
        parts.append(s_send); parts.append(s_recv)
    df = pd.concat(parts, axis=1).fillna(0).astype(np.int32)
    df.index.name = 'acct'; df = df.reset_index()
    return df


def _passthrough_features(txn, min_amt=500):
    """Group E: in-out matched pairs.

    Bucket amounts logarithmically (~5% step) so the join scales.
    A "match" requires |out_amt - in_amt| / in_amt <= 0.05 and date_out >= date_in
    within 7 days.
    """
    big = txn[txn['txn_amt'] >= min_amt].copy()
    big['amt_q'] = (np.log1p(big['txn_amt'].astype(float)) / 0.04).astype(int)

    ins = big[['to_acct', 'txn_date', 'txn_amt', 'amt_q']].rename(
        columns={'to_acct': 'acct', 'txn_date': 'date_in', 'txn_amt': 'amt_in'})
    outs = big[['from_acct', 'txn_date', 'txn_amt', 'amt_q']].rename(
        columns={'from_acct': 'acct', 'txn_date': 'date_out', 'txn_amt': 'amt_out'})

    pairs = ins.merge(outs, on=['acct', 'amt_q'])
    pairs['date_diff'] = pairs['date_out'].astype(np.int32) - pairs['date_in'].astype(np.int32)
    pairs = pairs[(pairs['date_diff'] >= 0) & (pairs['date_diff'] <= 7)]
    pairs['ratio'] = pairs['amt_out'] / pairs['amt_in']
    pairs = pairs[(pairs['ratio'] >= 0.95) & (pairs['ratio'] <= 1.05)]
    print(f"    pass-through candidate pairs: {len(pairs)}")

    parts = []
    for W in [1, 3, 7]:
        sub = pairs[pairs['date_diff'] <= W]
        cnt = sub.groupby('acct').size().rename(f'pt_cnt_{W}d')
        amt = sub.groupby('acct')['amt_in'].sum().rename(f'pt_amt_{W}d')
        parts.append(cnt); parts.append(amt)

    if len(pairs) > 0:
        age = pairs.groupby('acct')['date_diff'].agg(['min', 'mean']).rename(
            columns={'min': 'pt_age_min', 'mean': 'pt_age_mean'})
        parts.append(age)
        # ratio: matched in / total in (using big-amount in only as a proxy)
        matched_in_amt = pairs.groupby('acct')['amt_in'].sum().rename('matched_in_amt')
        total_in_amt = big.groupby('to_acct')['txn_amt'].sum().rename('total_in_amt')
        ratio_df = pd.concat([matched_in_amt, total_in_amt], axis=1)
        ratio_df.index.name = 'acct'
        ratio_df['pt_ratio'] = ratio_df['matched_in_amt'] / ratio_df['total_in_amt'].clip(lower=1)
        parts.append(ratio_df['pt_ratio'])

    df = pd.concat(parts, axis=1).fillna(0)
    df.index.name = 'acct'; df = df.reset_index()
    return df


def _freshness_features(txn, T):
    """Group F: first txn date."""
    send_first = txn.groupby('from_acct')['txn_date'].min().rename('send_first')
    recv_first = txn.groupby('to_acct')['txn_date'].min().rename('recv_first')
    df = pd.concat([send_first, recv_first], axis=1)
    df['first_txn_date_uni'] = df.min(axis=1).fillna(T)
    df['days_since_first'] = (T - df['first_txn_date_uni']).clip(lower=0)
    df['is_new_acct'] = (df['first_txn_date_uni'] > T - 14).astype(np.int8)
    df.index.name = 'acct'; df = df.reset_index()
    return df[['acct', 'first_txn_date_uni', 'days_since_first', 'is_new_acct']]


def behavioral_at_T(txn_full, T):
    t0 = time.time()
    txn = txn_full[txn_full['txn_date'] <= T]
    print(f"  T={T}: {len(txn)} txns")

    print("    A: acct_type ratios...")
    a = _ratio_features(txn, T)
    print("    B: self_txn...")
    b = _self_txn_features(txn)
    print("    C: rapid burst...")
    c = _burst_features(txn)
    print("    D: structuring...")
    d = _structuring_features(txn)
    print("    E: pass-through...")
    e = _passthrough_features(txn)
    print("    F: freshness...")
    f = _freshness_features(txn, T)

    out = a.merge(b, on='acct', how='outer') \
           .merge(c, on='acct', how='outer') \
           .merge(d, on='acct', how='outer') \
           .merge(e, on='acct', how='outer') \
           .merge(f, on='acct', how='outer')
    # Fill missing per column
    fill_zero = [c for c in NEW_COLS if c not in ['first_txn_date_uni']]
    for col in fill_zero:
        if col in out.columns:
            out[col] = out[col].fillna(0)
    out['first_txn_date_uni'] = out['first_txn_date_uni'].fillna(T)
    out['is_new_acct'] = out['is_new_acct'].fillna(0).astype(np.int8)
    print(f"  T={T}: done in {time.time()-t0:.1f}s, rows={len(out)}")
    return out


def main():
    t0 = time.time()
    print("Loading txn...")
    txn = pd.read_csv(TXN_FILE)
    print(f"  txns: {len(txn)}")

    snapshots = {}
    for T in [60, 75, 91, 121]:
        print(f"\nT={T}")
        snapshots[T] = behavioral_at_T(txn, T)

    print("\n=== Merge into v8 train (60/75/91) ===")
    train_v8 = pd.read_parquet(ROOT / 'feats_train_v8.parquet')
    print(f"train_v8: {train_v8.shape}, T_cuts: {sorted(train_v8['T_cut'].unique())}")
    train_v9_parts = []
    for T in [60, 75, 91]:
        sub = train_v8[train_v8['T_cut'] == T]
        b = snapshots[T]
        m = sub.merge(b, on='acct', how='left')
        for c in NEW_COLS:
            if c == 'first_txn_date_uni':
                m[c] = m[c].fillna(T)
            elif c == 'is_new_acct':
                m[c] = m[c].fillna(0).astype(np.int8)
            else:
                m[c] = m[c].fillna(0)
        train_v9_parts.append(m)
        print(f"  T={T}: {sub.shape} -> {m.shape}")
    train_v9 = pd.concat(train_v9_parts, ignore_index=True)
    print(f"train_v9: {train_v9.shape}")
    train_v9.to_parquet(ROOT / 'feats_train_v9.parquet', index=False)

    print("\n=== Merge into v8 extra (45/105) ===")
    try:
        train_extra = pd.read_parquet(ROOT / 'feats_train_extra_45_105_v8.parquet')
        for T in [45, 105]:
            print(f"  Computing T={T}...")
            snapshots[T] = behavioral_at_T(txn, T)
        parts = []
        for T in [45, 105]:
            sub = train_extra[train_extra['T_cut'] == T]
            b = snapshots[T]
            m = sub.merge(b, on='acct', how='left')
            for c in NEW_COLS:
                if c == 'first_txn_date_uni':
                    m[c] = m[c].fillna(T)
                elif c == 'is_new_acct':
                    m[c] = m[c].fillna(0).astype(np.int8)
                else:
                    m[c] = m[c].fillna(0)
            parts.append(m)
            print(f"  extra T={T}: {sub.shape} -> {m.shape}")
        extra_v9 = pd.concat(parts, ignore_index=True)
        extra_v9.to_parquet(ROOT / 'feats_train_extra_45_105_v9.parquet', index=False)
        print(f"  extra_v9: {extra_v9.shape}")
    except FileNotFoundError:
        print("  no v8 extras file, skipping")

    print("\n=== Merge into v8 test (T=121) ===")
    test_v8 = pd.read_parquet(ROOT / 'feats_test_v8.parquet')
    b = snapshots[121]
    test_v9 = test_v8.merge(b, on='acct', how='left')
    for c in NEW_COLS:
        if c == 'first_txn_date_uni':
            test_v9[c] = test_v9[c].fillna(121)
        elif c == 'is_new_acct':
            test_v9[c] = test_v9[c].fillna(0).astype(np.int8)
        else:
            test_v9[c] = test_v9[c].fillna(0)
    print(f"test_v9: {test_v9.shape}")
    test_v9.to_parquet(ROOT / 'feats_test_v9.parquet', index=False)

    print(f"\nDone in {time.time()-t0:.0f}s")


if __name__ == '__main__':
    main()
