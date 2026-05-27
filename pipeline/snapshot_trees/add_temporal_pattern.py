"""Add temporal-pattern features per snapshot."""
import argparse, time
import numpy as np
import pandas as pd
from pathlib import Path

ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT.parent / "初賽資料"


def parse_hour(s):
    try:
        return int(str(s).split(':')[0])
    except:
        return -1


def add_temporal_features(df_txn, T_cut, base_df):
    df = df_txn[df_txn['txn_date'] <= T_cut].copy()
    df['hour'] = df['txn_time'].map(parse_hour)
    t0 = time.time()
    # FROM side
    df_from = df.sort_values(['from_acct', 'txn_date', 'hour'])
    df_from['ts'] = df_from['txn_date'] * 24 + df_from['hour']
    df_from['gap'] = df_from.groupby('from_acct')['ts'].diff()
    send_gap = df_from.groupby('from_acct')['gap'].agg(
        send_gap_mean='mean', send_gap_std='std', send_gap_min='min', send_gap_max='max',
    )
    # TO side
    df_to = df.sort_values(['to_acct', 'txn_date', 'hour'])
    df_to['ts'] = df_to['txn_date'] * 24 + df_to['hour']
    df_to['gap'] = df_to.groupby('to_acct')['ts'].diff()
    recv_gap = df_to.groupby('to_acct')['gap'].agg(
        recv_gap_mean='mean', recv_gap_std='std', recv_gap_min='min', recv_gap_max='max',
    )
    # hour entropy
    send_hour_dist = df[df['hour'] >= 0].groupby(['from_acct', 'hour']).size().unstack(fill_value=0)
    send_hour_p = send_hour_dist.div(send_hour_dist.sum(axis=1).replace(0, 1), axis=0)
    send_hour_ent = -(send_hour_p * np.log(send_hour_p + 1e-9)).sum(axis=1)
    recv_hour_dist = df[df['hour'] >= 0].groupby(['to_acct', 'hour']).size().unstack(fill_value=0)
    recv_hour_p = recv_hour_dist.div(recv_hour_dist.sum(axis=1).replace(0, 1), axis=0)
    recv_hour_ent = -(recv_hour_p * np.log(recv_hour_p + 1e-9)).sum(axis=1)
    # day concentration / burst
    send_day_dist = df.groupby(['from_acct', 'txn_date']).size().unstack(fill_value=0)
    send_day_max_pct = send_day_dist.max(axis=1) / send_day_dist.sum(axis=1).replace(0, 1)
    send_day_burst = send_day_dist.max(axis=1)
    recv_day_dist = df.groupby(['to_acct', 'txn_date']).size().unstack(fill_value=0)
    recv_day_max_pct = recv_day_dist.max(axis=1) / recv_day_dist.sum(axis=1).replace(0, 1)
    recv_day_burst = recv_day_dist.max(axis=1)
    # repeat amount
    send_amt_repeat = df.groupby(['from_acct', 'txn_amt']).size().groupby('from_acct').max().rename('send_max_same_amt')
    recv_amt_repeat = df.groupby(['to_acct', 'txn_amt']).size().groupby('to_acct').max().rename('recv_max_same_amt')
    print(f'  temporal done in {time.time()-t0:.1f}s')

    out = pd.DataFrame(index=pd.Index([], name='acct'))
    out = out.join([
        send_gap, recv_gap,
        send_hour_ent.rename('send_hour_ent'),
        recv_hour_ent.rename('recv_hour_ent'),
        send_day_max_pct.rename('send_day_concentr'),
        recv_day_max_pct.rename('recv_day_concentr'),
        send_day_burst.rename('send_day_burst'),
        recv_day_burst.rename('recv_day_burst'),
        send_amt_repeat,
        recv_amt_repeat,
    ], how='outer').fillna(0).reset_index()
    out.columns = ['acct'] + list(out.columns[1:])
    base_df = base_df.merge(out, on='acct', how='left').fillna(0)
    return base_df


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--in-train', default=str(ROOT / 'feats_train_v4.parquet'))
    ap.add_argument('--in-test', default=str(ROOT / 'feats_test_v4.parquet'))
    ap.add_argument('--out-train', default=str(ROOT / 'feats_train_v5.parquet'))
    ap.add_argument('--out-test', default=str(ROOT / 'feats_test_v5.parquet'))
    args = ap.parse_args()

    df_txn = pd.read_csv(DATA_DIR / 'acct_transaction.csv')
    train = pd.read_parquet(args.in_train)
    test = pd.read_parquet(args.in_test)
    print(f'in: train={train.shape}, test={test.shape}')

    out_list = []
    for T_cut in sorted(train['T_cut'].unique()):
        print(f'\n=== T_cut={T_cut} ===')
        sub = train[train['T_cut'] == T_cut].copy()
        sub = add_temporal_features(df_txn, T_cut, sub)
        out_list.append(sub)
    train_new = pd.concat(out_list, ignore_index=True)
    train_new.to_parquet(args.out_train, index=False)
    print(f'\ntrain_new: {train_new.shape}')

    print('\n=== TEST (T=121) ===')
    test_new = add_temporal_features(df_txn, 121, test)
    test_new.to_parquet(args.out_test, index=False)
    print(f'test_new: {test_new.shape}')


if __name__ == '__main__':
    main()
