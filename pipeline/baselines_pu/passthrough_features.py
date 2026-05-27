"""Pass-through mule signatures: in/out transaction alignment.

For each account, look at every (incoming_txn, outgoing_txn) pair and compute:
  - Time alignment: how soon after receiving does money go out?
  - Amount alignment: does outgoing amount match incoming?
  - Path consistency: same counterparties on both sides?

Mule pass-through pattern:
  - Receive money at time T from source S
  - Send money at time T+small to destination D
  - Amount sent ~ amount received
  - Often consistent within a single day

Features:
  pt_same_day_pairs              count of (in, out) pairs on same day
  pt_within_24h_pairs            count of (in, out) pairs within 24h
  pt_min_in_out_gap_minutes      min time gap from any in to any out (minutes)
  pt_median_in_out_gap_minutes   median gap
  pt_amt_match_count             count of (in, out) pairs with amounts within 10%
  pt_amt_match_rate              fraction of in-txns matched to an out-txn (same day, similar amount)
  pt_total_volume                in+out total volume
  pt_volume_throughput           min(in,out) / max(in,out)
  pt_distinct_in_partners        distinct counterparties (in side)
  pt_distinct_out_partners       distinct counterparties (out side)
  pt_partner_overlap             # accts that appear both as source and dest

Implementation: process per-day windows to keep complexity bounded.
"""
from __future__ import annotations

from pathlib import Path
import time
import numpy as np
import pandas as pd

from features import _load_txn, CACHE_DIR

OUT_FILE = CACHE_DIR / "passthrough_features.parquet"


def _txn_minutes(txn: pd.DataFrame) -> pd.Series:
    """Convert (date, hour, minute) to global minutes-from-day0."""
    return (txn["txn_date"].astype(np.int32) * 24 * 60
            + txn["txn_hour"].astype(np.int32) * 60
            + txn["txn_minute"].astype(np.int32))


def build(force: bool = False) -> pd.DataFrame:
    if OUT_FILE.exists() and not force:
        return pd.read_parquet(OUT_FILE)
    t0 = time.time()
    txn = _load_txn()
    txn["mins"] = _txn_minutes(txn)
    accts = pd.unique(np.concatenate([txn["from_acct"].values, txn["to_acct"].values]))

    # For each acct: collect its incoming txns (acct = to_acct) and outgoing (acct = from_acct).
    # We need pairs on same day with similar amount. Use a hash-join per day.
    print(f"[passthrough] joining same-day in/out per acct... ({len(txn):,} txns)")

    # Same-day in-out join keyed on (acct, day)
    # incoming side: for each (to_acct, day) -> list of (mins, amt, from_acct)
    # outgoing side: for each (from_acct, day) -> list of (mins, amt, to_acct)
    # We want pairs where in.mins <= out.mins (in came before out).

    in_df = txn[["to_acct", "txn_date", "mins", "txn_amt", "from_acct"]].rename(columns={
        "to_acct": "acct", "txn_date": "day", "mins": "in_mins",
        "txn_amt": "in_amt", "from_acct": "in_partner"
    })
    out_df = txn[["from_acct", "txn_date", "mins", "txn_amt", "to_acct"]].rename(columns={
        "from_acct": "acct", "txn_date": "day", "mins": "out_mins",
        "txn_amt": "out_amt", "to_acct": "out_partner"
    })
    # Pre-aggregate to keep join size manageable: for each (acct, day), keep min-mins-in and max-mins-out
    print(f"[passthrough] same-day cross-join...")
    same_day = in_df.merge(out_df, on=["acct", "day"], how="inner")
    # Only consider out >= in (out happened after in)
    same_day = same_day[same_day["out_mins"] >= same_day["in_mins"]].copy()
    same_day["gap_min"] = same_day["out_mins"] - same_day["in_mins"]
    same_day["amt_ratio"] = np.minimum(same_day["in_amt"], same_day["out_amt"]) / np.maximum(same_day["in_amt"], same_day["out_amt"])
    same_day["amt_match"] = (same_day["amt_ratio"] >= 0.9).astype(np.int8)  # within 10%
    same_day["amt_match_loose"] = (same_day["amt_ratio"] >= 0.7).astype(np.int8)
    print(f"[passthrough] joined pairs: {len(same_day):,}")

    print("[passthrough] aggregating per acct...")
    agg = same_day.groupby("acct").agg(
        pt_same_day_pairs=("gap_min", "size"),
        pt_min_gap_min=("gap_min", "min"),
        pt_median_gap_min=("gap_min", "median"),
        pt_mean_gap_min=("gap_min", "mean"),
        pt_amt_match_pairs=("amt_match", "sum"),
        pt_amt_match_loose_pairs=("amt_match_loose", "sum"),
        pt_distinct_in_partners=("in_partner", "nunique"),
        pt_distinct_out_partners=("out_partner", "nunique"),
        pt_avg_amt_ratio=("amt_ratio", "mean"),
    ).reset_index()

    # Within-24h cross-day pairs: out_day == in_day+1 and out_mins-in_mins < 24h
    # (this is a stretch goal; skipping for now to keep tractable)

    # Add partner overlap (in_partner == out_partner) feature
    print("[passthrough] partner overlap...")
    same_day["partner_overlap"] = (same_day["in_partner"] == same_day["out_partner"]).astype(np.int8)
    overlap = same_day.groupby("acct")["partner_overlap"].sum().reset_index().rename(columns={"partner_overlap": "pt_partner_overlap_pairs"})
    agg = agg.merge(overlap, on="acct", how="left").fillna(0)

    out = pd.DataFrame({"acct": accts}).merge(agg, on="acct", how="left").fillna(0.0)
    out["pt_amt_match_rate"] = out["pt_amt_match_pairs"] / (out["pt_same_day_pairs"] + 1)
    out.to_parquet(OUT_FILE, index=False)
    print(f"[passthrough] saved {OUT_FILE}  shape={out.shape}  ({time.time()-t0:.1f}s)")
    return out


if __name__ == "__main__":
    df = build(force=True)
    print(df.head())
    print(df.describe().T[["mean", "max"]])
