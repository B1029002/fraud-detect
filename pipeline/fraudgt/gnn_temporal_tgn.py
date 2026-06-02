"""Temporal Graph Network (TGN) for mule-account detection.

Unlike the static FraudGT, this processes the 4.4M transactions as a TIME-ORDERED
event stream. Each account has a memory vector updated (via GRU + time encoding)
on every incident transaction, so the model sees the *sequence* and *timing* of
flows -- information the static GAT discards.

Node classification setup:
  - events: transactions sorted by (date,time); msg = 11-dim edge features
  - memory updated chronologically; focal loss applied on TRAIN esun nodes as
    they appear in event batches
  - static 208-dim handcrafted features are projected and concatenated to the
    temporal embedding before the decoder (so TGN is >= as informed as static)
  - after the full stream pass, every esun node's final embedding -> score

Outputs: result_tgn_scores.csv (test), result_tgn_oof.csv (train OOF).
"""
import os, time, warnings
warnings.filterwarnings("ignore")
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.data import TemporalData
from torch_geometric.nn import TGNMemory, TransformerConv
from torch_geometric.nn.models.tgn import (IdentityMessage, LastAggregator,
                                           LastNeighborLoader, TimeEncoder)
from sklearn.preprocessing import QuantileTransformer
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import roc_auc_score

DATA = "/home/railohail/esun-ai-competition-2025-tutorial/V3.1/初賽資料"
FEAT = "/tmp/features_stage1.parquet"
DEV = int(os.environ.get("TGN_DEV", "2"))
MEM_DIM, TIME_DIM, EMB_DIM = 100, 100, 100
EPOCHS = 6
BATCH = 200_000
LR = 1e-3
NBR_SIZE = 10
FOCAL_A, FOCAL_G = 0.25, 2.0
N_FOLDS = 3
SEED = 42
DAY = 86400


def focal(logits, y, a=FOCAL_A, g=FOCAL_G):
    bce = F.binary_cross_entropy_with_logits(logits, y, reduction="none")
    p = torch.sigmoid(logits); pt = p * y + (1 - p) * (1 - y)
    at = a * y + (1 - a) * (1 - y)
    return (at * (1 - pt) ** g * bce).mean()


class GraphAttn(nn.Module):
    def __init__(self, in_ch, out_ch, msg_dim, time_enc):
        super().__init__()
        self.time_enc = time_enc
        edge_dim = msg_dim + time_enc.out_channels
        self.conv = TransformerConv(in_ch, out_ch // 2, heads=2, dropout=0.1, edge_dim=edge_dim)

    def forward(self, x, last_update, edge_index, t, msg):
        rel_t = last_update[edge_index[0]] - t
        rel_t_enc = self.time_enc(rel_t.to(x.dtype))
        edge_attr = torch.cat([rel_t_enc, msg], dim=-1)
        return self.conv(x, edge_index, edge_attr)


class Decoder(nn.Module):
    def __init__(self, emb_dim, raw_dim, hid=128):
        super().__init__()
        self.proj = nn.Sequential(nn.Linear(raw_dim, hid), nn.ReLU(), nn.Dropout(0.2))
        self.out = nn.Sequential(nn.Linear(emb_dim + hid, hid), nn.ReLU(), nn.Dropout(0.2), nn.Linear(hid, 1))

    def forward(self, z, raw):
        return self.out(torch.cat([z, self.proj(raw)], dim=-1)).squeeze(-1)


def load():
    txn = pd.read_csv(f"{DATA}/acct_transaction.csv")
    alert = set(pd.read_csv(f"{DATA}/acct_alert.csv")["acct"])
    test = pd.read_csv(f"{DATA}/acct_predict.csv")["acct"].values
    feat = pd.read_parquet(FEAT)
    return txn, alert, test, feat


def build_stream(txn, feat, device):
    # global node index over ALL accounts
    accts = feat["acct"].values
    N = len(accts)
    idx = pd.Series(np.arange(N), index=accts)
    # keep only txns whose both endpoints are known in feat
    txn = txn[txn["from_acct"].isin(idx.index) & txn["to_acct"].isin(idx.index)].copy()
    src = idx.loc[txn["from_acct"].values].values
    dst = idx.loc[txn["to_acct"].values].values
    secs = pd.to_timedelta(txn["txn_time"].astype(str)).dt.total_seconds().values
    t = (txn["txn_date"].values.astype(np.int64) * DAY + secs).astype(np.int64)

    # edge features (msg), same recipe as FraudGT
    log_amt = np.log1p(txn["txn_amt"].values.astype(np.float32))
    log_amt = (log_amt - log_amt.mean()) / max(log_amt.std(), 1e-6)
    hour = txn["txn_time"].astype(str).str.slice(0, 2).astype(int).values.astype(np.float32) / 24.0
    date_n = txn["txn_date"].values.astype(np.float32) / 121.0
    is_self = (txn["is_self_txn"] == "Y").astype(np.float32).values
    cross = (txn["from_acct_type"] != txn["to_acct_type"]).astype(np.float32).values
    ch = txn["channel_type"].fillna("UNK").astype(str)
    ch_oh = np.stack([(ch == c).astype(np.float32).values for c in ["03", "04", "06", "01", "02", "UNK"]], axis=1)
    msg = np.concatenate([log_amt[:, None], hour[:, None], date_n[:, None],
                          is_self[:, None], cross[:, None], ch_oh], axis=1).astype(np.float32)

    order = np.argsort(t, kind="stable")
    data = TemporalData(
        src=torch.from_numpy(src[order]).long(),
        dst=torch.from_numpy(dst[order]).long(),
        t=torch.from_numpy(t[order]).long(),
        msg=torch.from_numpy(msg[order]),
    )
    # static node features
    fc = [c for c in feat.columns if c not in ("acct", "is_esun")]
    X = np.nan_to_num(feat[fc].values.astype(np.float32))
    X = QuantileTransformer(n_quantiles=2000, output_distribution="normal",
                            subsample=200000, random_state=SEED).fit_transform(X).astype(np.float32)
    return data, idx, X, N, feat["is_esun"].astype(bool).values, accts


def run_pass(memory, gnn, dec, nbr, data, raw_x, device, train_mask_t, y_t, opt=None):
    """One chronological pass. If opt given -> train (loss on train nodes in batch)."""
    memory.reset_state(); nbr.reset_state()
    train = opt is not None
    tot_loss, nb = 0.0, 0
    for s in range(0, data.num_events, BATCH):
        e = min(s + BATCH, data.num_events)
        src, dst, t, msg = data.src[s:e], data.dst[s:e], data.t[s:e], data.msg[s:e]
        n_id = torch.cat([src, dst]).unique()
        n_id, edge_index, e_id = nbr(n_id.to(device))
        assoc = torch.empty(raw_x.size(0), dtype=torch.long, device=device)
        assoc[n_id] = torch.arange(n_id.size(0), device=device)
        z, last_update = memory(n_id)
        z = gnn(z, last_update, edge_index, data.t.to(device)[e_id], data.msg.to(device)[e_id])
        if train:
            # labelled train esun nodes present in this batch
            batch_nodes = n_id
            lbl_mask = train_mask_t[batch_nodes]
            if lbl_mask.any():
                raw = raw_x[batch_nodes][lbl_mask]
                logit = dec(z[lbl_mask], raw)
                loss = focal(logit, y_t[batch_nodes][lbl_mask])
                opt.zero_grad(); loss.backward(); opt.step()
                tot_loss += float(loss); nb += 1
        memory.update_state(src.to(device), dst.to(device), t.to(device), msg.to(device))
        nbr.insert(src.to(device), dst.to(device))
        memory.detach()
    return tot_loss / max(nb, 1)


@torch.no_grad()
def score_nodes(memory, gnn, dec, nbr, data, raw_x, node_ids, device):
    """Read final embeddings for given esun node ids -> sigmoid scores."""
    out = torch.zeros(len(node_ids), device=device)
    assoc = torch.empty(raw_x.size(0), dtype=torch.long, device=device)
    for s in range(0, len(node_ids), 20000):
        e = min(s + 20000, len(node_ids))
        nid = node_ids[s:e].to(device)
        n_id, edge_index, e_id = nbr(nid)
        assoc[n_id] = torch.arange(n_id.size(0), device=device)
        z, last_update = memory(n_id)
        z = gnn(z, last_update, edge_index, data.t.to(device)[e_id], data.msg.to(device)[e_id])
        out[s:e] = torch.sigmoid(dec(z[assoc[nid]], raw_x[nid]))
    return out.cpu().numpy()


def main():
    torch.manual_seed(SEED); np.random.seed(SEED)
    device = torch.device(f"cuda:{DEV}")
    print(f"device {device}; loading...")
    txn, alert, test, feat = load()
    data, idx, X, N, is_esun, accts = build_stream(txn, feat, device)
    print(f"N={N} events={data.num_events}")
    raw_x = torch.from_numpy(X).to(device)

    esun_ids = np.where(is_esun)[0]
    esun_accts = accts[esun_ids]
    y = np.array([1 if a in alert else 0 for a in esun_accts], dtype=np.float32)
    test_set = set(test)
    in_test = np.array([a in test_set for a in esun_accts])
    # active filter like FraudGT
    deg = np.zeros(N);
    np.add.at(deg, data.src.numpy(), 1); np.add.at(deg, data.dst.numpy(), 1)
    active = deg[esun_ids] >= 5
    train_pool = (~in_test) & active
    print(f"esun={len(esun_ids)} train_pool={train_pool.sum()} pos={int(y[train_pool].sum())} test={in_test.sum()}")

    test_node_ids = torch.from_numpy(esun_ids[in_test]).long()
    test_accts = esun_accts[in_test]

    skf = StratifiedKFold(n_splits=N_FOLDS, shuffle=True, random_state=SEED)
    pool_idx = np.where(train_pool)[0]
    oof = np.zeros(len(pool_idx), dtype=np.float32)
    test_folds = np.zeros((N_FOLDS, len(test_accts)), dtype=np.float32)

    for fold, (tr, va) in enumerate(skf.split(pool_idx, y[pool_idx])):
        print(f"\n=== Fold {fold+1}/{N_FOLDS} ===")
        memory = TGNMemory(N, data.msg.size(-1), MEM_DIM, TIME_DIM,
                           message_module=IdentityMessage(data.msg.size(-1), MEM_DIM, TIME_DIM),
                           aggregator_module=LastAggregator()).to(device)
        gnn = GraphAttn(MEM_DIM, EMB_DIM, data.msg.size(-1), TimeEncoder(TIME_DIM).to(device)).to(device)
        dec = Decoder(EMB_DIM, X.shape[1]).to(device)
        nbr = LastNeighborLoader(N, size=NBR_SIZE, device=device)
        opt = torch.optim.Adam(list(memory.parameters()) + list(gnn.parameters()) + list(dec.parameters()), lr=LR)

        tr_global = esun_ids[pool_idx[tr]]
        tmask = torch.zeros(N, dtype=torch.bool, device=device); tmask[tr_global] = True
        y_full = torch.zeros(N, device=device); y_full[esun_ids] = torch.from_numpy(y).to(device)

        for ep in range(1, EPOCHS + 1):
            t0 = time.time()
            memory.train(); gnn.train(); dec.train()
            loss = run_pass(memory, gnn, dec, nbr, data, raw_x, device, tmask, y_full, opt)
            # eval on val
            memory.eval(); gnn.eval(); dec.eval()
            va_global = torch.from_numpy(esun_ids[pool_idx[va]]).long()
            vs = score_nodes(memory, gnn, dec, nbr, data, raw_x, va_global, device)
            auc = roc_auc_score(y[pool_idx[va]], vs)
            print(f"  ep{ep} loss={loss:.4f} val_auc={auc:.4f} ({time.time()-t0:.0f}s)")

        # final OOF + test for this fold
        memory.eval(); gnn.eval(); dec.eval()
        va_global = torch.from_numpy(esun_ids[pool_idx[va]]).long()
        oof[va] = score_nodes(memory, gnn, dec, nbr, data, raw_x, va_global, device)
        test_folds[fold] = score_nodes(memory, gnn, dec, nbr, data, raw_x, test_node_ids, device)
        del memory, gnn, dec, nbr; torch.cuda.empty_cache()

    print(f"\nOOF AUC = {roc_auc_score(y[pool_idx], oof):.4f}")
    pd.DataFrame({"acct": esun_accts[pool_idx], "fraudgt_oof": oof}).to_csv(
        "/home/railohail/esun-ai-competition-2025-tutorial/result_tgn_oof.csv", index=False)
    pd.DataFrame({"acct": test_accts, "score": test_folds.mean(0)}).to_csv(
        "/home/railohail/esun-ai-competition-2025-tutorial/result_tgn_scores.csv", index=False)
    print("saved result_tgn_scores.csv / result_tgn_oof.csv")


if __name__ == "__main__":
    main()
