"""Temporal and money-flow features per account.

Captures the "mule signature":
  - Short active window (newly created → bursts → abandoned)
  - Money flows through, not retained
  - Specific hour-of-day / day-of-week patterns

Features:
  active_days                 distinct days with any activity
  active_days_ratio           active_days / 131 (data range)
  first_txn_date              first txn date (account age proxy)
  last_txn_date               last txn date
  active_span                 last - first txn date
  max_txn_per_day             max single-day count
  max_amt_per_day             max single-day amount
  day_concentration           max_txn_per_day / total_txns
  hour_concentration          max txns in a single hour / total_txns
  weekend_rate                fraction of txns on day mod 7 in {5,6}  (approximate)
  midnight_rate               fraction of txns in [0,6) hours
  business_hour_rate          fraction of txns in [9,17) hours
  pass_through_rate           amt_out_sum / (amt_in_sum + 1)
  net_retention_rate          (amt_in - amt_out) / (amt_in + amt_out + 1)
  in_out_balance              | log((amt_in+1)/(amt_out+1)) |
  median_in_out_gap_days      median day-gap between consecutive in then out txns
  first_in_to_first_out       days between first inflow and first outflow
"""
from __future__ import annotations

from pathlib import Path
import time
import numpy as np
import pandas as pd

from features import _load_txn, CACHE_DIR

OUT_FILE = CACHE_DIR / "temporal_features.parquet"


def build(force: bool = False) -> pd.DataFrame:
    if OUT_FILE.exists() and not force:
        return pd.read_parquet(OUT_FILE)
    t0 = time.time()
    txn = _load_txn()
    # Outflows by from_acct, inflows by to_acct
    txn["day_of_week"] = (txn["txn_date"].values % 7).astype(np.int8)
    txn["is_weekend"] = (txn["day_of_week"] >= 5).astype(np.int8)
    txn["is_midnight"] = (txn["txn_hour"] < 6).astype(np.int8)
    txn["is_business"] = ((txn["txn_hour"] >= 9) & (txn["txn_hour"] < 17)).astype(np.int8)

    # For sender (from_acct) side
    print("[temporal] aggregating sender side...")
    snd = txn.groupby("from_acct").agg(
        f_first_date=("txn_date", "min"),
        f_last_date=("txn_date", "max"),
        f_n_active_days=("txn_date", "nunique"),
        f_total_amt_out=("txn_amt", "sum"),
        f_weekend_rate=("is_weekend", "mean"),
        f_midnight_rate=("is_midnight", "mean"),
        f_business_rate=("is_business", "mean"),
    ).reset_index().rename(columns={"from_acct": "acct"})

    print("[temporal] aggregating receiver side...")
    rcv = txn.groupby("to_acct").agg(
        t_first_date=("txn_date", "min"),
        t_last_date=("txn_date", "max"),
        t_n_active_days=("txn_date", "nunique"),
        t_total_amt_in=("txn_amt", "sum"),
    ).reset_index().rename(columns={"to_acct": "acct"})

    # max single-day txn count (sender side)
    print("[temporal] max day-bursts...")
    max_day_snd = (
        txn.groupby(["from_acct", "txn_date"]).size().reset_index(name="n")
        .groupby("from_acct")["n"].agg(["max"]).rename(columns={"max": "f_max_txn_per_day"})
        .reset_index().rename(columns={"from_acct": "acct"})
    )
    max_day_rcv = (
        txn.groupby(["to_acct", "txn_date"]).size().reset_index(name="n")
        .groupby("to_acct")["n"].agg(["max"]).rename(columns={"max": "t_max_txn_per_day"})
        .reset_index().rename(columns={"to_acct": "acct"})
    )

    # max single-hour txn count (sender side)
    max_hour_snd = (
        txn.groupby(["from_acct", "txn_date", "txn_hour"]).size().reset_index(name="n")
        .groupby("from_acct")["n"].agg(["max"]).rename(columns={"max": "f_max_txn_per_hour"})
        .reset_index().rename(columns={"from_acct": "acct"})
    )

    # First in to first out (per account)
    print("[temporal] first-in-to-first-out...")
    first_out = txn.groupby("from_acct")["txn_date"].min().rename("first_out_date").reset_index().rename(columns={"from_acct": "acct"})
    first_in = txn.groupby("to_acct")["txn_date"].min().rename("first_in_date").reset_index().rename(columns={"to_acct": "acct"})

    print("[temporal] merging...")
    df = pd.DataFrame({"acct": pd.unique(np.concatenate([txn["from_acct"].unique(), txn["to_acct"].unique()]))})
    df = (df.merge(snd, on="acct", how="left")
            .merge(rcv, on="acct", how="left")
            .merge(max_day_snd, on="acct", how="left")
            .merge(max_day_rcv, on="acct", how="left")
            .merge(max_hour_snd, on="acct", how="left")
            .merge(first_out, on="acct", how="left")
            .merge(first_in, on="acct", how="left")
            .fillna(0.0))

    # Derived ratios
    df["f_active_span"] = df["f_last_date"] - df["f_first_date"]
    df["t_active_span"] = df["t_last_date"] - df["t_first_date"]
    df["f_days_ratio"] = df["f_n_active_days"] / 131.0
    df["t_days_ratio"] = df["t_n_active_days"] / 131.0
    df["pass_through_rate"] = df["f_total_amt_out"] / (df["t_total_amt_in"] + 1.0)
    df["net_retention"] = (df["t_total_amt_in"] - df["f_total_amt_out"]) / (df["t_total_amt_in"] + df["f_total_amt_out"] + 1.0)
    df["in_out_log_balance"] = np.log1p(df["t_total_amt_in"]) - np.log1p(df["f_total_amt_out"])
    df["first_in_to_first_out"] = df["first_out_date"] - df["first_in_date"]
    df["account_freshness"] = 131 - np.minimum(df["f_first_date"].replace(0, 131), df["t_first_date"].replace(0, 131))
    df["short_burst"] = (df["f_active_span"] <= 7).astype(np.int8) & (df["f_n_active_days"] >= 1).astype(np.int8)
    df["narrow_window"] = ((df["f_active_span"] > 0) & (df["f_active_span"] <= 14)).astype(np.int8)

    df.to_parquet(OUT_FILE, index=False)
    print(f"[temporal] saved {OUT_FILE}  shape={df.shape}  ({time.time()-t0:.1f}s)")
    return df


if __name__ == "__main__":
    df = build(force=True)
    print(df.head())
    print(df.describe().T[["mean", "max"]])
