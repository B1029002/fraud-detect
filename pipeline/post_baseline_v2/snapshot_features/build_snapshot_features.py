"""
Build snapshot features at a given T_cut (railohail-style).

For each T_cut:
  - Filter txns to txn_date <= T_cut
  - Build the same 200+ handcrafted features as build_features_no_leak.py
  - Add an `alert_known_at_T_cut` flag column (alerts with event_date <= T_cut)
  - Save to /tmp/features_T{T_cut}.parquet

Usage:
  T_CUT=91 python3 build_snapshot_features.py
  T_CUT=121 python3 build_snapshot_features.py
"""
import os
import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
from scipy import sparse

DATA_DIR = os.path.expanduser('~/esun-ai-competition-2025-tutorial/smmdata')
T_CUT = int(os.environ.get("T_CUT", "91"))
OUT_PATH = f"/tmp/features_T{T_CUT}.parquet"


def _parse_hour(s):
    return s.astype(str).str.slice(0, 2).astype(int)


def build_account_features(df_txn, max_date_for_recency):
    print("Building account features...")
    df = df_txn.copy()
    df["hour"] = _parse_hour(df["txn_time"])
    df["is_twd"] = (df["currency_type"] == "TWD").astype(int)
    df["is_round"] = ((df["txn_amt"] % 1000 == 0) & (df["txn_amt"] >= 1000)).astype(int)
    df["is_big_round"] = ((df["txn_amt"] % 10000 == 0) & (df["txn_amt"] >= 10000)).astype(int)
    df["log_amt"] = np.log1p(df["txn_amt"])
    df["is_night"] = ((df["hour"] >= 23) | (df["hour"] <= 5)).astype(int)
    df["is_morning"] = ((df["hour"] >= 6) & (df["hour"] <= 11)).astype(int)
    df["is_self"] = (df["is_self_txn"] == "Y").astype(int)
    df["to_other_bank"] = (df["to_acct_type"] == 2).astype(int)
    df["from_other_bank"] = (df["from_acct_type"] == 2).astype(int)
    df["is_cross_bank"] = (df["from_acct_type"] != df["to_acct_type"]).astype(int)

    MAX_DATE = max_date_for_recency

    print(" - sender features...")
    g_from = df.groupby("from_acct")
    feat_from = pd.DataFrame({
        "send_cnt": g_from.size(),
        "send_amt_sum": g_from["txn_amt"].sum(),
        "send_amt_mean": g_from["txn_amt"].mean(),
        "send_amt_std": g_from["txn_amt"].std(),
        "send_amt_max": g_from["txn_amt"].max(),
        "send_amt_min": g_from["txn_amt"].min(),
        "send_amt_median": g_from["txn_amt"].median(),
        "send_log_amt_mean": g_from["log_amt"].mean(),
        "send_log_amt_std": g_from["log_amt"].std(),
        "send_unique_to": g_from["to_acct"].nunique(),
        "send_unique_days": g_from["txn_date"].nunique(),
        "send_first_day": g_from["txn_date"].min(),
        "send_last_day": g_from["txn_date"].max(),
        "send_night_ratio": g_from["is_night"].mean(),
        "send_morning_ratio": g_from["is_morning"].mean(),
        "send_self_ratio": g_from["is_self"].mean(),
        "send_round_ratio": g_from["is_round"].mean(),
        "send_big_round_ratio": g_from["is_big_round"].mean(),
        "send_twd_ratio": g_from["is_twd"].mean(),
        "send_to_other_bank_ratio": g_from["to_other_bank"].mean(),
        "send_cross_bank_ratio": g_from["is_cross_bank"].mean(),
        "send_hour_mean": g_from["hour"].mean(),
        "send_hour_std": g_from["hour"].std(),
    }).fillna(0)
    feat_from["send_active_span"] = feat_from["send_last_day"] - feat_from["send_first_day"] + 1
    feat_from["send_density"] = feat_from["send_cnt"] / feat_from["send_active_span"].clip(lower=1)
    feat_from["send_unique_per_txn"] = feat_from["send_unique_to"] / feat_from["send_cnt"].clip(lower=1)
    feat_from["send_recency"] = MAX_DATE - feat_from["send_last_day"]
    feat_from["send_inactive_ratio"] = 1 - feat_from["send_unique_days"] / feat_from["send_active_span"].clip(lower=1)

    print(" - receiver features...")
    g_to = df.groupby("to_acct")
    feat_to = pd.DataFrame({
        "recv_cnt": g_to.size(),
        "recv_amt_sum": g_to["txn_amt"].sum(),
        "recv_amt_mean": g_to["txn_amt"].mean(),
        "recv_amt_std": g_to["txn_amt"].std(),
        "recv_amt_max": g_to["txn_amt"].max(),
        "recv_amt_min": g_to["txn_amt"].min(),
        "recv_amt_median": g_to["txn_amt"].median(),
        "recv_log_amt_mean": g_to["log_amt"].mean(),
        "recv_log_amt_std": g_to["log_amt"].std(),
        "recv_unique_from": g_to["from_acct"].nunique(),
        "recv_unique_days": g_to["txn_date"].nunique(),
        "recv_first_day": g_to["txn_date"].min(),
        "recv_last_day": g_to["txn_date"].max(),
        "recv_night_ratio": g_to["is_night"].mean(),
        "recv_morning_ratio": g_to["is_morning"].mean(),
        "recv_self_ratio": g_to["is_self"].mean(),
        "recv_round_ratio": g_to["is_round"].mean(),
        "recv_big_round_ratio": g_to["is_big_round"].mean(),
        "recv_twd_ratio": g_to["is_twd"].mean(),
        "recv_from_other_bank_ratio": g_to["from_other_bank"].mean(),
        "recv_cross_bank_ratio": g_to["is_cross_bank"].mean(),
        "recv_hour_mean": g_to["hour"].mean(),
        "recv_hour_std": g_to["hour"].std(),
    }).fillna(0)
    feat_to["recv_active_span"] = feat_to["recv_last_day"] - feat_to["recv_first_day"] + 1
    feat_to["recv_density"] = feat_to["recv_cnt"] / feat_to["recv_active_span"].clip(lower=1)
    feat_to["recv_unique_per_txn"] = feat_to["recv_unique_from"] / feat_to["recv_cnt"].clip(lower=1)
    feat_to["recv_recency"] = MAX_DATE - feat_to["recv_last_day"]
    feat_to["recv_inactive_ratio"] = 1 - feat_to["recv_unique_days"] / feat_to["recv_active_span"].clip(lower=1)

    print(" - channel entropy...")
    ch_from = df.groupby(["from_acct", "channel_type"]).size().unstack(fill_value=0)
    ch_to = df.groupby(["to_acct", "channel_type"]).size().unstack(fill_value=0)
    p_from = ch_from.div(ch_from.sum(axis=1), axis=0).fillna(0)
    p_to = ch_to.div(ch_to.sum(axis=1), axis=0).fillna(0)
    feat_from["send_channel_entropy"] = -(p_from * np.log(p_from + 1e-12)).sum(axis=1)
    feat_from["send_channel_unique"] = (ch_from > 0).sum(axis=1)
    feat_to["recv_channel_entropy"] = -(p_to * np.log(p_to + 1e-12)).sum(axis=1)
    feat_to["recv_channel_unique"] = (ch_to > 0).sum(axis=1)

    print(" - daily burst...")
    d_from = df.groupby(["from_acct", "txn_date"]).agg(cnt=("txn_amt", "size"), amt=("txn_amt", "sum"))
    feat_from["send_max_day_cnt"] = d_from["cnt"].groupby(level=0).max()
    feat_from["send_max_day_amt"] = d_from["amt"].groupby(level=0).max()
    feat_from["send_mean_day_cnt"] = d_from["cnt"].groupby(level=0).mean()
    feat_from["send_std_day_cnt"] = d_from["cnt"].groupby(level=0).std()
    feat_from["send_burst_ratio"] = feat_from["send_max_day_cnt"] / feat_from["send_mean_day_cnt"].clip(lower=0.1)
    d_to = df.groupby(["to_acct", "txn_date"]).agg(cnt=("txn_amt", "size"), amt=("txn_amt", "sum"))
    feat_to["recv_max_day_cnt"] = d_to["cnt"].groupby(level=0).max()
    feat_to["recv_max_day_amt"] = d_to["amt"].groupby(level=0).max()
    feat_to["recv_mean_day_cnt"] = d_to["cnt"].groupby(level=0).mean()
    feat_to["recv_std_day_cnt"] = d_to["cnt"].groupby(level=0).std()
    feat_to["recv_burst_ratio"] = feat_to["recv_max_day_cnt"] / feat_to["recv_mean_day_cnt"].clip(lower=0.1)

    print(" - multi-window recency...")
    for win in (30, 14, 7):
        cut = MAX_DATE - win
        d_recent = df[df["txn_date"] > cut]
        r_from = d_recent.groupby("from_acct").agg(**{
            f"send_w{win}_cnt": ("txn_amt", "size"),
            f"send_w{win}_amt": ("txn_amt", "sum"),
            f"send_w{win}_uniq_to": ("to_acct", "nunique"),
        })
        r_to = d_recent.groupby("to_acct").agg(**{
            f"recv_w{win}_cnt": ("txn_amt", "size"),
            f"recv_w{win}_amt": ("txn_amt", "sum"),
            f"recv_w{win}_uniq_from": ("from_acct", "nunique"),
        })
        feat_from = feat_from.join(r_from, how="left").fillna(0)
        feat_to = feat_to.join(r_to, how="left").fillna(0)
        feat_from[f"send_w{win}_ratio"] = feat_from[f"send_w{win}_cnt"] / feat_from["send_cnt"].clip(lower=1)
        feat_to[f"recv_w{win}_ratio"] = feat_to[f"recv_w{win}_cnt"] / feat_to["recv_cnt"].clip(lower=1)

    print(" - merging...")
    feat_from.index.name = "acct"
    feat_to.index.name = "acct"
    feat = feat_from.join(feat_to, how="outer").fillna(0)

    feat["net_amt"] = feat["recv_amt_sum"] - feat["send_amt_sum"]
    feat["net_cnt"] = feat["recv_cnt"] - feat["send_cnt"]
    feat["total_cnt"] = feat["recv_cnt"] + feat["send_cnt"]
    feat["total_amt"] = feat["recv_amt_sum"] + feat["send_amt_sum"]
    feat["send_recv_ratio"] = feat["send_amt_sum"] / (feat["recv_amt_sum"] + 1)
    feat["recv_send_ratio"] = feat["recv_amt_sum"] / (feat["send_amt_sum"] + 1)
    feat["flow_imbalance"] = np.abs(feat["net_amt"]) / (feat["total_amt"] + 1)
    feat["min_first_day"] = np.minimum(feat["send_first_day"].replace(0, 999), feat["recv_first_day"].replace(0, 999))
    feat["min_first_day"] = feat["min_first_day"].replace(999, 0)
    feat["max_last_day"] = np.maximum(feat["send_last_day"], feat["recv_last_day"])
    feat["lifetime"] = feat["max_last_day"] - feat["min_first_day"] + 1
    feat["age_days"] = MAX_DATE - feat["min_first_day"]

    recv_days = df.groupby(["to_acct", "txn_date"]).size().reset_index(name="rd")
    send_days = df.groupby(["from_acct", "txn_date"]).size().reset_index(name="sd")
    recv_days.columns = ["acct", "txn_date", "rd"]
    send_days.columns = ["acct", "txn_date", "sd"]
    both = pd.merge(recv_days, send_days, on=["acct", "txn_date"], how="inner")
    rts = both.groupby("acct").size().rename("recv_send_same_day_cnt")
    feat = feat.join(rts, how="left").fillna({"recv_send_same_day_cnt": 0})
    feat["recv_send_same_day_ratio"] = feat["recv_send_same_day_cnt"] / feat["send_unique_days"].clip(lower=1)

    feat = feat.reset_index()
    if "acct" not in feat.columns:
        feat.rename(columns={"index": "acct"}, inplace=True)
    return feat


def build_graph_features(df_txn):
    print("Building graph features (degrees + PR)...")
    df = df_txn[["from_acct", "to_acct"]].copy()
    out_deg = df.groupby("from_acct")["to_acct"].nunique().rename("out_degree")
    in_deg = df.groupby("to_acct")["from_acct"].nunique().rename("in_degree")
    deg = pd.concat([out_deg, in_deg], axis=1).fillna(0)
    deg.index.name = "acct"
    deg = deg.reset_index()
    all_accts = pd.unique(pd.concat([df["from_acct"], df["to_acct"]], ignore_index=True))
    acct_idx = {a: i for i, a in enumerate(all_accts)}
    n = len(all_accts)
    rows = df["to_acct"].map(acct_idx).values
    cols = df["from_acct"].map(acct_idx).values
    out_arr = np.zeros(n); np.add.at(out_arr, cols, 1.0)
    weights = 1.0 / np.maximum(out_arr[cols], 1.0)
    M = sparse.csr_matrix((weights, (rows, cols)), shape=(n, n))
    pr = np.ones(n) / n
    for _ in range(20):
        pr = 0.15 / n + 0.85 * (M @ pr)
    rows2 = df["from_acct"].map(acct_idx).values
    cols2 = df["to_acct"].map(acct_idx).values
    in_arr = np.zeros(n); np.add.at(in_arr, cols2, 1.0)
    weights2 = 1.0 / np.maximum(in_arr[cols2], 1.0)
    M2 = sparse.csr_matrix((weights2, (rows2, cols2)), shape=(n, n))
    pr2 = np.ones(n) / n
    for _ in range(20):
        pr2 = 0.15 / n + 0.85 * (M2 @ pr2)
    pr_df = pd.DataFrame({"acct": all_accts, "pagerank": pr, "pagerank_rev": pr2})
    return deg.merge(pr_df, on="acct", how="left").fillna(0)


def build_hop1_alert(df_txn, alert_known):
    """For each acct, count txns with alert-known counterparties."""
    print(f"Building hop1-alert features (alerts known: {len(alert_known)})...")
    df = df_txn[["from_acct", "to_acct", "txn_amt"]].copy()
    df["to_is_alert"] = df["to_acct"].isin(alert_known).astype(int)
    df["from_is_alert"] = df["from_acct"].isin(alert_known).astype(int)
    from_agg = df.groupby("from_acct").agg(
        hop1_send_to_alert_cnt=("to_is_alert", "sum"),
        hop1_send_to_alert_amt=("txn_amt", lambda x: x[df.loc[x.index, "to_is_alert"] == 1].sum()),
    ).rename_axis("acct").reset_index()
    to_agg = df.groupby("to_acct").agg(
        hop1_recv_from_alert_cnt=("from_is_alert", "sum"),
        hop1_recv_from_alert_amt=("txn_amt", lambda x: x[df.loc[x.index, "from_is_alert"] == 1].sum()),
    ).rename_axis("acct").reset_index()
    return from_agg.merge(to_agg, on="acct", how="outer").fillna(0)


def main():
    print(f"=== Building snapshot features at T_cut={T_CUT} ===")
    df_txn_raw = pd.read_csv(os.path.join(DATA_DIR, "acct_transaction.csv"))
    df_alert = pd.read_csv(os.path.join(DATA_DIR, "acct_alert.csv"))
    print(f"  raw txn: {len(df_txn_raw)}  alerts: {len(df_alert)}")

    df_txn = df_txn_raw[df_txn_raw["txn_date"] <= T_CUT].reset_index(drop=True)
    print(f"  txn at T_cut={T_CUT}: {len(df_txn)}")

    alert_known = set(df_alert[df_alert["event_date"] <= T_CUT]["acct"])
    print(f"  alerts known: {len(alert_known)}/{len(df_alert)}")

    feat = build_account_features(df_txn, max_date_for_recency=T_CUT)

    # is_esun
    type_from = df_txn_raw[["from_acct", "from_acct_type"]].drop_duplicates("from_acct").rename(
        columns={"from_acct": "acct", "from_acct_type": "_t1"})
    type_to = df_txn_raw[["to_acct", "to_acct_type"]].drop_duplicates("to_acct").rename(
        columns={"to_acct": "acct", "to_acct_type": "_t2"})
    feat = feat.merge(type_from, on="acct", how="left").merge(type_to, on="acct", how="left")
    feat["is_esun"] = ((feat["_t1"] == 1) | (feat["_t2"] == 1)).astype(int)
    feat.drop(columns=["_t1", "_t2"], inplace=True)

    g = build_graph_features(df_txn)
    feat = feat.merge(g, on="acct", how="left").fillna(0)

    h1 = build_hop1_alert(df_txn, alert_known)
    feat = feat.merge(h1, on="acct", how="left").fillna(0)

    # ---- Counterparty profile aggregations (v11-style at snapshot time) ----
    print("Building counterparty-profile features (1-hop in/out aggregations)...")
    profile_cols = [
        "acct", "total_cnt", "total_amt", "send_amt_sum", "send_amt_max",
        "send_active_span", "out_degree", "in_degree", "pagerank",
        "age_days", "recv_cross_bank_ratio", "send_cross_bank_ratio",
    ]
    profile_cols = [c for c in profile_cols if c in feat.columns]
    bf = feat[profile_cols].set_index("acct")

    edges = df_txn[["from_acct", "to_acct"]].copy()
    eo = edges.join(bf.add_prefix("to_"), on="to_acct")
    agg_cols_o = [f"to_{c}" for c in profile_cols if c != "acct"]
    out_agg = eo.groupby("from_acct")[agg_cols_o].agg(["mean", "max", "std"])
    out_agg.columns = ["nbr_out_" + "_".join(c) for c in out_agg.columns]
    out_agg = out_agg.fillna(0).reset_index().rename(columns={"from_acct": "acct"})

    ei = edges.join(bf.add_prefix("from_"), on="from_acct")
    agg_cols_i = [f"from_{c}" for c in profile_cols if c != "acct"]
    in_agg = ei.groupby("to_acct")[agg_cols_i].agg(["mean", "max", "std"])
    in_agg.columns = ["nbr_in_" + "_".join(c) for c in in_agg.columns]
    in_agg = in_agg.fillna(0).reset_index().rename(columns={"to_acct": "acct"})

    nbr = out_agg.merge(in_agg, on="acct", how="outer").fillna(0)
    feat = feat.merge(nbr, on="acct", how="left").fillna(0)
    print(f"  added neighbor agg cols (1-hop): {len([c for c in nbr.columns if c != 'acct'])}")

    # Ensure all accts (from raw data) are in feat (even if filtered out by T_cut)
    all_accts_raw = pd.unique(pd.concat([df_txn_raw["from_acct"], df_txn_raw["to_acct"]]))
    missing = set(all_accts_raw) - set(feat["acct"])
    if missing:
        print(f"  re-adding {len(missing)} accts that had no txn at T_cut")
        df_missing = pd.DataFrame({"acct": list(missing)})
        for c in feat.columns:
            if c != "acct":
                df_missing[c] = 0
        type_map_from = df_txn_raw.set_index("from_acct")["from_acct_type"].to_dict()
        type_map_to = df_txn_raw.set_index("to_acct")["to_acct_type"].to_dict()
        is_esun_arr = np.array([(type_map_from.get(a) == 1 or type_map_to.get(a) == 1) for a in df_missing["acct"]], dtype=int)
        df_missing["is_esun"] = is_esun_arr
        feat = pd.concat([feat, df_missing], ignore_index=True)

    # Add alert_known_at_snapshot flag (1 if acct was an alert by T_cut)
    feat["alert_known_at_snapshot"] = feat["acct"].isin(alert_known).astype(int)

    print(f"\n(Finish) snapshot feat shape: {feat.shape}")
    feat.to_parquet(OUT_PATH)
    print(f"Saved {OUT_PATH}")


if __name__ == "__main__":
    main()
