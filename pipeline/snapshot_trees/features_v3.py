"""Time-cut snapshot features (adapted from friend's features_v3.py).

KEY IDEA: feature snapshot at T_cut uses txn_date <= T_cut, label = alert in
(T_cut, T_cut + label_window]. Aligns train and test distributions.
"""
import numpy as np
import pandas as pd
from pathlib import Path

DATA_DIR = Path(__file__).resolve().parents[1] / "初賽資料"
TXN_FILE = DATA_DIR / "acct_transaction.csv"
ALERT_FILE = DATA_DIR / "acct_alert.csv"
PREDICT_FILE = DATA_DIR / "acct_predict.csv"


def _entropy(counts):
    counts = np.asarray(counts, dtype=float)
    s = counts.sum()
    if s <= 0:
        return 0.0
    p = counts[counts > 0] / s
    return float(-(p * np.log(p)).sum())


def _parse_hour(s):
    try:
        return int(str(s).split(':')[0])
    except Exception:
        return -1


def _agg(df, by, prefix):
    g = df.groupby(by)['txn_amt']
    out = pd.DataFrame({
        f'{prefix}_cnt': g.size(),
        f'{prefix}_sum': g.sum(),
        f'{prefix}_max': g.max(),
        f'{prefix}_mean': g.mean(),
        f'{prefix}_std': g.std().fillna(0),
        f'{prefix}_median': g.median(),
    })
    out[f'{prefix}_log_sum'] = np.log1p(out[f'{prefix}_sum'])
    out[f'{prefix}_round1k'] = df.assign(_r=(df['txn_amt'] % 1000 == 0).astype(int)).groupby(by)['_r'].mean()
    out[f'{prefix}_near50k'] = df.assign(_n=((df['txn_amt'] >= 45000) & (df['txn_amt'] < 50000)).astype(int)).groupby(by)['_n'].sum()
    return out


def _temporal(df, by, prefix, T_cut):
    g = df.groupby(by)
    out = pd.DataFrame({
        f'{prefix}_active_days': g['txn_date'].nunique(),
        f'{prefix}_first_date': g['txn_date'].min(),
        f'{prefix}_last_date': g['txn_date'].max(),
    })
    out[f'{prefix}_days_since_last'] = T_cut - out[f'{prefix}_last_date']
    out[f'{prefix}_date_span'] = out[f'{prefix}_last_date'] - out[f'{prefix}_first_date']
    out[f'{prefix}_velocity'] = g.size() / (out[f'{prefix}_date_span'] + 1)
    daily = df.groupby([by, 'txn_date']).size()
    out[f'{prefix}_burst_max'] = daily.groupby(level=0).max()
    hour = df['txn_time'].map(_parse_hour)
    night = ((hour >= 0) & (hour < 7)).astype(int)
    out[f'{prefix}_night_ratio'] = df.assign(_n=night).groupby(by)['_n'].mean()
    return out


def _channel(df, by, prefix):
    ch = df.groupby([by, 'channel_type']).size().unstack(fill_value=0)
    cu = df.groupby([by, 'currency_type']).size().unstack(fill_value=0)
    out = pd.DataFrame({
        f'{prefix}_ch_ent': ch.apply(lambda r: _entropy(r.values), axis=1),
        f'{prefix}_cu_ent': cu.apply(lambda r: _entropy(r.values), axis=1),
        f'{prefix}_fx_ratio': df.assign(_f=(df['currency_type'] != 'TWD').astype(int)).groupby(by)['_f'].mean(),
        f'{prefix}_n_ch': (ch > 0).sum(axis=1),
    })
    return out


def _counterparty(df):
    out = pd.DataFrame({
        'out_unique': df.groupby('from_acct')['to_acct'].nunique(),
        'in_unique': df.groupby('to_acct')['from_acct'].nunique(),
        'out_deg': df.groupby('from_acct').size(),
        'in_deg': df.groupby('to_acct').size(),
        'out_ext': df.assign(_e=(df['to_acct_type'].astype(str) == '2').astype(int)).groupby('from_acct')['_e'].mean(),
        'in_ext': df.assign(_e=(df['from_acct_type'].astype(str) == '2').astype(int)).groupby('to_acct')['_e'].mean(),
    })
    out.index.name = 'acct'
    return out


def _fan_fast(df):
    in_d = df.groupby(['to_acct', 'txn_date'])['txn_amt'].sum().reset_index().rename(columns={'to_acct': 'a', 'txn_date': 'd', 'txn_amt': 'i'})
    out_d = df.groupby(['from_acct', 'txn_date'])['txn_amt'].sum().reset_index().rename(columns={'from_acct': 'a', 'txn_date': 'd', 'txn_amt': 'o'})
    j = in_d.merge(out_d, on='a')
    j = j[(j['d_y'] >= j['d_x']) & (j['d_y'] <= j['d_x'] + 1)]
    j['fr'] = np.minimum(j.i, j.o) / (np.maximum(j.i, j.o) + 1)
    ff = j.groupby('a').agg(fast_flow_cnt=('fr', 'size'),
                            fast_flow_amt=('o', 'sum'),
                            fast_flow_mean=('fr', 'mean'))
    ff.index.name = 'acct'
    return ff


def _hop1_alert(df, alert_set_at_T):
    df = df.copy()
    df['to_is_alert'] = df['to_acct'].isin(alert_set_at_T)
    df['from_is_alert'] = df['from_acct'].isin(alert_set_at_T)
    s1 = df[df.to_is_alert].groupby('from_acct').agg(
        h1_send_alert_cnt=('txn_amt', 'size'),
        h1_send_alert_amt=('txn_amt', 'sum'),
        h1_send_alert_uniq=('to_acct', 'nunique'),
    )
    s2 = df[df.from_is_alert].groupby('to_acct').agg(
        h1_recv_alert_cnt=('txn_amt', 'size'),
        h1_recv_alert_amt=('txn_amt', 'sum'),
        h1_recv_alert_uniq=('from_acct', 'nunique'),
    )
    out = pd.concat([s1, s2], axis=1).fillna(0)
    out.index.name = 'acct'
    return out


def build_snapshot(df_txn, df_alert, T_cut, window=None):
    df = df_txn[df_txn['txn_date'] <= T_cut].copy()
    if window is not None:
        df = df[df['txn_date'] >= T_cut - window + 1].copy()
    alert_known = set(df_alert[df_alert['event_date'] <= T_cut]['acct'])
    print(f'  [T={T_cut}] txns={len(df)}, alerts_known={len(alert_known)}')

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

    ft = df_txn[['from_acct', 'from_acct_type']].rename(columns={'from_acct': 'acct', 'from_acct_type': 't'})
    tt = df_txn[['to_acct', 'to_acct_type']].rename(columns={'to_acct': 'acct', 'to_acct_type': 't'})
    at = pd.concat([ft, tt]).drop_duplicates('acct').set_index('acct')
    at['is_esun'] = (at['t'].astype(str) == '1').astype(int)
    blocks.append(at[['is_esun']])

    feats = pd.concat(blocks, axis=1).fillna(0).reset_index()
    feats = feats.rename(columns={'index': 'acct'})
    feats['T_cut'] = T_cut
    if 'recv_sum' in feats and 'send_sum' in feats:
        feats['net_amt'] = feats['recv_sum'] - feats['send_sum']
        feats['flow_ratio'] = feats['recv_sum'] / (feats['send_sum'] + 1)
    return feats


def make_train_test_v3(df_txn, df_alert, df_test, T_train=91, T_test=121, label_window=30):
    print(f'[v3] T_train={T_train}, T_test={T_test}, label_window={label_window}')
    print('Building TRAIN snapshot...')
    feats_train = build_snapshot(df_txn, df_alert, T_train)
    print('Building TEST snapshot...')
    feats_test = build_snapshot(df_txn, df_alert, T_test)

    train_pos_mask = (df_alert['event_date'] > T_train) & (df_alert['event_date'] <= T_train + label_window)
    train_pos_accts = set(df_alert[train_pos_mask]['acct'])
    alert_known_at_T_train = set(df_alert[df_alert['event_date'] <= T_train]['acct'])

    print(f'train positives (alert in (T_train, T_train+{label_window}]): {len(train_pos_accts)}')
    print(f'alerts known at T_train (excluded): {len(alert_known_at_T_train)}')

    test_acct = set(df_test['acct'])
    train_mask = (feats_train['is_esun'] == 1) & (~feats_train['acct'].isin(test_acct)) & (~feats_train['acct'].isin(alert_known_at_T_train))
    feats_train = feats_train[train_mask].reset_index(drop=True)
    y_train = feats_train['acct'].isin(train_pos_accts).astype(int).values
    print(f'train final size: {len(feats_train)}, positives: {int(y_train.sum())} ({y_train.mean():.4f})')

    feats_test = df_test[['acct']].merge(feats_test, on='acct', how='left').fillna(0)
    print(f'test size: {len(feats_test)}')

    return feats_train, feats_test, y_train


if __name__ == '__main__':
    df_txn = pd.read_csv(TXN_FILE)
    df_alert = pd.read_csv(ALERT_FILE)
    df_test = pd.read_csv(PREDICT_FILE)
    feats_train, feats_test, y_train = make_train_test_v3(df_txn, df_alert, df_test, T_train=91, T_test=121, label_window=30)
    feats_train['__y__'] = y_train
    out_dir = Path(__file__).resolve().parent
    feats_train.to_parquet(out_dir / 'feats_train_v3.parquet', index=False)
    feats_test.to_parquet(out_dir / 'feats_test_v3.parquet', index=False)
    print(f'saved: feats_train_v3.parquet ({feats_train.shape}), feats_test_v3.parquet ({feats_test.shape})')
