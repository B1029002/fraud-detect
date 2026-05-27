"""Shared V3.1 feature engineering.

Builds two per-account feature frames (sender view and receiver view) plus
optional cross-group "magic" features over peers sharing channel/currency.
The labels come from acct_alert.csv (positives) and acct_predict.csv (eval set).
Negatives for training are sampled from the universe of accounts that appear in
acct_transaction.csv but are neither alerts nor in the predict set.
"""
from __future__ import annotations

import os
from pathlib import Path
import joblib
import numpy as np
import pandas as pd

DATA_DIR = Path(__file__).resolve().parents[1] / "初賽資料"
CACHE_DIR = Path(__file__).resolve().parent / "cache"
CACHE_DIR.mkdir(exist_ok=True, parents=True)

TXN_FILE = DATA_DIR / "acct_transaction.csv"
ALERT_FILE = DATA_DIR / "acct_alert.csv"
PREDICT_FILE = DATA_DIR / "acct_predict.csv"


def _load_txn() -> pd.DataFrame:
    cache = CACHE_DIR / "txn.parquet"
    if cache.exists():
        return pd.read_parquet(cache)
    df = pd.read_csv(TXN_FILE)
    df["txn_amt"] = df["txn_amt"].astype(np.float64)
    df["txn_date"] = df["txn_date"].astype(np.int32)
    df["txn_hour"] = df["txn_time"].str.slice(0, 2).astype(np.int16)
    df["txn_minute"] = df["txn_time"].str.slice(3, 5).astype(np.int16)
    df.drop(columns=["txn_time"], inplace=True)
    df.to_parquet(cache, index=False)
    return df


def _agg_one_side(txn: pd.DataFrame, side: str) -> pd.DataFrame:
    """side: 'from_acct' (sender view) or 'to_acct' (receiver view)."""
    other = "to_acct" if side == "from_acct" else "from_acct"
    g = txn.groupby(side, sort=False)
    feats = pd.DataFrame({"acct": g.size().index})
    feats["txn_cnt"] = g.size().to_numpy()
    feats["amt_sum"] = g["txn_amt"].sum().to_numpy()
    feats["amt_mean"] = g["txn_amt"].mean().to_numpy()
    feats["amt_std"] = g["txn_amt"].std().fillna(0.0).to_numpy()
    feats["amt_min"] = g["txn_amt"].min().to_numpy()
    feats["amt_max"] = g["txn_amt"].max().to_numpy()
    feats["amt_median"] = g["txn_amt"].median().to_numpy()
    feats["unique_counterparty"] = g[other].nunique().to_numpy()
    feats["unique_channel"] = g["channel_type"].nunique().to_numpy()
    feats["unique_currency"] = g["currency_type"].nunique().to_numpy()
    feats["unique_dates"] = g["txn_date"].nunique().to_numpy()
    feats["date_min"] = g["txn_date"].min().to_numpy()
    feats["date_max"] = g["txn_date"].max().to_numpy()
    feats["date_range"] = feats["date_max"] - feats["date_min"]
    feats["self_txn_rate"] = (
        g.apply(lambda x: (x["is_self_txn"] == "Y").mean(), include_groups=False)
        .reindex(feats["acct"])
        .to_numpy()
    )
    feats["hour_mean"] = g["txn_hour"].mean().to_numpy()
    feats["hour_std"] = g["txn_hour"].std().fillna(0.0).to_numpy()
    feats["night_rate"] = (
        g.apply(lambda x: ((x["txn_hour"] < 6) | (x["txn_hour"] >= 22)).mean(), include_groups=False)
        .reindex(feats["acct"])
        .to_numpy()
    )
    # counterparty-type mix
    feats["cp_type1_rate"] = (
        g.apply(lambda x: (x[f"{other}_type"] == 1).mean(), include_groups=False)
        .reindex(feats["acct"])
        .to_numpy()
    )
    # txns per active day
    feats["txn_per_day"] = feats["txn_cnt"] / feats["unique_dates"].clip(lower=1)
    feats["amt_per_day"] = feats["amt_sum"] / feats["unique_dates"].clip(lower=1)
    feats = feats.add_prefix(f"{side[:1]}_")
    feats = feats.rename(columns={f"{side[:1]}_acct": "acct"})
    return feats


def build_account_features(use_cache: bool = True) -> pd.DataFrame:
    """Return per-account features: sender + receiver views concatenated."""
    cache = CACHE_DIR / "account_features.parquet"
    if use_cache and cache.exists():
        return pd.read_parquet(cache)
    txn = _load_txn()
    snd = _agg_one_side(txn, "from_acct")
    rcv = _agg_one_side(txn, "to_acct")
    feats = pd.merge(snd, rcv, on="acct", how="outer")
    feats = feats.fillna(0.0)
    feats["out_in_cnt_ratio"] = feats["f_txn_cnt"] / (feats["t_txn_cnt"] + 1)
    feats["out_in_amt_ratio"] = feats["f_amt_sum"] / (feats["t_amt_sum"] + 1)
    feats["net_flow"] = feats["f_amt_sum"] - feats["t_amt_sum"]
    feats.to_parquet(cache, index=False)
    return feats


def build_cross_group_features(use_cache: bool = True) -> pd.DataFrame:
    """Magic features: per-account averages relative to peer accounts that
    share the same dominant channel / currency. Returns one row per acct.
    """
    cache = CACHE_DIR / "cross_group_features.parquet"
    if use_cache and cache.exists():
        return pd.read_parquet(cache)
    txn = _load_txn()

    chan_avg = txn.groupby("channel_type")["txn_amt"].mean()
    cur_avg = txn.groupby("currency_type")["txn_amt"].mean()
    txn["amt_vs_chan_avg"] = txn["txn_amt"] / txn["channel_type"].map(chan_avg)
    txn["amt_vs_cur_avg"] = txn["txn_amt"] / txn["currency_type"].map(cur_avg)

    # encode channel/currency as int categorical codes
    chan_codes = {v: i for i, v in enumerate(sorted(txn["channel_type"].unique()))}
    cur_codes = {v: i for i, v in enumerate(sorted(txn["currency_type"].unique()))}
    txn["chan_code"] = txn["channel_type"].map(chan_codes).astype(np.int16)
    txn["cur_code"] = txn["currency_type"].map(cur_codes).astype(np.int16)

    def _peer(side: str) -> pd.DataFrame:
        g = txn.groupby(side, sort=False)
        out = pd.DataFrame({"acct": g.size().index})
        out[f"{side[:1]}_amt_vs_chan_avg_mean"] = g["amt_vs_chan_avg"].mean().to_numpy()
        out[f"{side[:1]}_amt_vs_chan_avg_max"] = g["amt_vs_chan_avg"].max().to_numpy()
        out[f"{side[:1]}_amt_vs_cur_avg_mean"] = g["amt_vs_cur_avg"].mean().to_numpy()
        out[f"{side[:1]}_amt_vs_cur_avg_max"] = g["amt_vs_cur_avg"].max().to_numpy()
        out[f"{side[:1]}_top_channel"] = g["chan_code"].agg(lambda s: s.mode().iloc[0]).astype(np.int16).to_numpy()
        out[f"{side[:1]}_top_currency"] = g["cur_code"].agg(lambda s: s.mode().iloc[0]).astype(np.int16).to_numpy()
        return out

    snd = _peer("from_acct")
    rcv = _peer("to_acct")
    cross = pd.merge(snd, rcv, on="acct", how="outer")
    for c in ["f_top_channel", "t_top_channel", "f_top_currency", "t_top_currency"]:
        if c in cross.columns:
            cross[c] = cross[c].fillna(-1).astype(np.int16)
    cross = cross.fillna(0.0)
    cross.to_parquet(cache, index=False)
    return cross


def build_labels_and_split(seed: int = 29, neg_per_pos: int = 20):
    """Return train/eval splits.

    Positives: accounts in acct_alert.csv (with event_date as side info).
    Eval set: acct_predict.csv accounts (predict labels for these).
    Negatives for training: accounts that appear in txn but are not alert and
    not in the predict set, sampled at neg_per_pos x #positives.
    """
    alerts = pd.read_csv(ALERT_FILE)
    predict = pd.read_csv(PREDICT_FILE)
    txn = _load_txn()
    all_accts = pd.unique(np.concatenate([txn["from_acct"].unique(), txn["to_acct"].unique()]))

    alert_set = set(alerts["acct"])
    predict_set = set(predict["acct"])
    candidate_neg = np.array([a for a in all_accts if a not in alert_set and a not in predict_set])
    rng = np.random.default_rng(seed)
    n_neg = min(len(candidate_neg), neg_per_pos * len(alert_set))
    chosen_neg = rng.choice(candidate_neg, size=n_neg, replace=False)

    pos = pd.DataFrame({"acct": list(alert_set), "label": 1})
    neg = pd.DataFrame({"acct": chosen_neg, "label": 0})
    train = pd.concat([pos, neg], ignore_index=True).sample(frac=1.0, random_state=seed).reset_index(drop=True)
    return train, predict[["acct"]].copy()


def make_train_eval_frames(use_cache: bool = True, seed: int = 29, neg_per_pos: int = 20, include_cross: bool = True):
    feats = build_account_features(use_cache=use_cache)
    if include_cross:
        cross = build_cross_group_features(use_cache=use_cache)
        feats = pd.merge(feats, cross, on="acct", how="left").fillna(0.0)
    train, eval_accts = build_labels_and_split(seed=seed, neg_per_pos=neg_per_pos)
    train = pd.merge(train, feats, on="acct", how="left").fillna(0.0)
    eval_df = pd.merge(eval_accts, feats, on="acct", how="left").fillna(0.0)
    return train, eval_df


if __name__ == "__main__":
    feats = build_account_features()
    print("account_features:", feats.shape)
    cross = build_cross_group_features()
    print("cross_group_features:", cross.shape)
    train, eval_df = make_train_eval_frames()
    print("train:", train.shape, "positives:", int(train["label"].sum()))
    print("eval:", eval_df.shape)
