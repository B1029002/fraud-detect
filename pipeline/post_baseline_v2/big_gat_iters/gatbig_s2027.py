"""
Stage 3: FraudGT-style heterogeneous graph transformer.

Design:
  - Heterogeneous nodes: 'esun' (玉山), 'other' (他行)
  - 8 directed edge types covering all sender→receiver combinations + reverse
  - HeteroConv + GATv2Conv per relation (edge-aware attention)
  - Edge features: log_amt, hour, date_norm, is_self, cross_bank, channel one-hot, reverse_flag
  - Node features: 208-dim cached handcrafted (loaded from features_stage1.parquet)
  - Focal loss + NeighborLoader for scalable training
  - Train ONLY on E.Sun nodes with known labels (positives + activity-filtered negatives)
  - Predict on E.Sun test nodes
  - Threshold: 5% domain prior (NO peeking at internal labels)

Run:
  LD_LIBRARY_PATH=/home/chris/miniconda3/envs/test/lib/python3.10/site-packages/nvidia/cusparselt/lib \
      ~/miniconda3/envs/test/bin/python3 gnn_stage3_fraudgt.py
"""
import os
import time
import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.data import HeteroData
from torch_geometric.loader import NeighborLoader
from torch_geometric.nn import HeteroConv, GATv2Conv

from sklearn.preprocessing import QuantileTransformer
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import roc_auc_score


# ============================================================================
# Configuration
# ============================================================================
DATA_DIR = os.path.expanduser('~/esun-ai-competition-2025-tutorial/smmdata')
FEATURE_CACHE = "/tmp/features_stage1.parquet"
DEVICE_ID = 2
EPOCHS = 40
BATCH_SIZE_TRAIN = 768
BATCH_SIZE_EVAL = 4096
HIDDEN = 384
NUM_LAYERS = 3
NUM_HEADS = 8
NUM_NEIGHBORS = [30, 20, 10]
LR = 2e-3
WEIGHT_DECAY = 1e-4
FOCAL_ALPHA = 0.25
FOCAL_GAMMA = 2.0
N_SPLITS = 5
SEED = 2027
ACTIVITY_THRESHOLD = 5
EARLY_STOP_PATIENCE = 5
K_PRIOR = 0.05  # 5% positive base rate (domain prior for fraud detection)


# ============================================================================
# Data Loading
# ============================================================================
def load_data():
    print("Loading raw data...")
    df_txn = pd.read_csv(os.path.join(DATA_DIR, "acct_transaction.csv"))
    df_alert = pd.read_csv(os.path.join(DATA_DIR, "acct_alert.csv"))
    df_test = pd.read_csv(os.path.join(DATA_DIR, "acct_predict.csv"))
    print(f"  txn={len(df_txn)} alert={len(df_alert)} test={len(df_test)}")
    print(f"Loading cached features from {FEATURE_CACHE}...")
    feat = pd.read_parquet(FEATURE_CACHE)
    print(f"  features: {feat.shape}")
    return df_txn, df_alert, df_test, feat


# ============================================================================
# Heterogeneous Graph Construction
# ============================================================================
def build_hetero_graph(df_txn, feat, df_alert, df_test):
    """
    Build a HeteroData with:
      - 2 node types: 'esun', 'other'
      - 8 edge types: 4 directed combinations + 4 reverse
      - Edge features include log_amt, hour, date_norm, is_self, cross_bank,
        channel_onehot, and a reverse-flag
    """
    print("Building heterogeneous graph...")

    # ---- Determine node types per account ----
    # Use the is_esun column (True if account ever transacted via ESun side type=1)
    if "is_esun" not in feat.columns:
        raise ValueError("feat must contain is_esun column")

    esun_mask = feat["is_esun"].astype(bool).values
    esun_accts = feat.loc[esun_mask, "acct"].values
    other_accts = feat.loc[~esun_mask, "acct"].values
    print(f"  esun nodes: {len(esun_accts)}  other nodes: {len(other_accts)}")

    # Build acct -> (node_type, local_idx)
    esun_idx = {a: i for i, a in enumerate(esun_accts)}
    other_idx = {a: i for i, a in enumerate(other_accts)}

    # ---- Node features ----
    drop_cols = {"acct", "is_esun"}
    feat_cols = [c for c in feat.columns if c not in drop_cols]
    X_all = feat[feat_cols].fillna(0).values.astype(np.float32)
    X_all = np.nan_to_num(X_all, nan=0.0, posinf=0.0, neginf=0.0)
    print(f"  raw X: {X_all.shape}")

    # Quantile-transform globally for consistent scaling across node types
    qt = QuantileTransformer(n_quantiles=2000, output_distribution="normal",
                             subsample=200000, random_state=SEED).fit(X_all)
    X_all = qt.transform(X_all).astype(np.float32)

    X_esun = X_all[esun_mask]
    X_other = X_all[~esun_mask]
    print(f"  X_esun: {X_esun.shape}  X_other: {X_other.shape}")

    # ---- Edge features (shared across all edge types) ----
    print("  building edges...")
    log_amt = np.log1p(df_txn["txn_amt"].values.astype(np.float32))
    log_amt = (log_amt - log_amt.mean()) / max(log_amt.std(), 1e-6)
    hour = df_txn["txn_time"].astype(str).str.slice(0, 2).astype(int).values.astype(np.float32) / 24.0
    date_norm = df_txn["txn_date"].values.astype(np.float32) / 121.0
    is_self = (df_txn["is_self_txn"] == "Y").astype(np.float32).values
    cross_bank = (df_txn["from_acct_type"] != df_txn["to_acct_type"]).astype(np.float32).values
    ch = df_txn["channel_type"].fillna("UNK").astype(str)
    ch_top = ["03", "04", "06", "01", "02", "UNK"]
    ch_oh = np.stack([(ch == c).astype(np.float32).values for c in ch_top], axis=1)

    base_attr = np.concatenate([
        log_amt[:, None], hour[:, None], date_norm[:, None],
        is_self[:, None], cross_bank[:, None], ch_oh,
    ], axis=1)
    edge_dim = base_attr.shape[1] + 1  # + reverse-flag
    print(f"  edge feature dim: {edge_dim}")

    # ---- Build edges per type ----
    from_acct_type = df_txn["from_acct_type"].values
    to_acct_type = df_txn["to_acct_type"].values
    from_acct_arr = df_txn["from_acct"].values
    to_acct_arr = df_txn["to_acct"].values

    # Pre-compute per-row source/destination node-type and local index
    src_is_esun = (from_acct_type == 1)
    dst_is_esun = (to_acct_type == 1)

    src_local = np.zeros(len(df_txn), dtype=np.int64)
    for i, a in enumerate(from_acct_arr):
        src_local[i] = esun_idx[a] if src_is_esun[i] else other_idx[a]
    dst_local = np.zeros(len(df_txn), dtype=np.int64)
    for i, a in enumerate(to_acct_arr):
        dst_local[i] = esun_idx[a] if dst_is_esun[i] else other_idx[a]

    print("  partitioning edges...")
    data = HeteroData()
    data["esun"].x = torch.from_numpy(X_esun)
    data["other"].x = torch.from_numpy(X_other)
    data["esun"].num_nodes = len(esun_accts)
    data["other"].num_nodes = len(other_accts)

    # 4 forward relations
    for src_type_is_esun, dst_type_is_esun in [(True, True), (True, False), (False, True), (False, False)]:
        mask = (src_is_esun == src_type_is_esun) & (dst_is_esun == dst_type_is_esun)
        if mask.sum() == 0:
            continue
        s = src_local[mask]
        d = dst_local[mask]
        attr = base_attr[mask]
        # forward
        rev_flag = np.zeros((attr.shape[0], 1), dtype=np.float32)
        attr_f = np.concatenate([attr, rev_flag], axis=1)
        src_name = "esun" if src_type_is_esun else "other"
        dst_name = "esun" if dst_type_is_esun else "other"
        rel = "sends"
        data[(src_name, rel, dst_name)].edge_index = torch.from_numpy(np.stack([s, d], axis=0))
        data[(src_name, rel, dst_name)].edge_attr = torch.from_numpy(attr_f)
        # reverse (so message flows both ways)
        rev_flag = np.ones((attr.shape[0], 1), dtype=np.float32)
        attr_r = np.concatenate([attr, rev_flag], axis=1)
        rel_rev = "rev_sends"
        data[(dst_name, rel_rev, src_name)].edge_index = torch.from_numpy(np.stack([d, s], axis=0))
        data[(dst_name, rel_rev, src_name)].edge_attr = torch.from_numpy(attr_r)
        print(f"   {src_name} -> {dst_name}: {mask.sum()}")

    # ---- Labels and masks (only on ESun nodes) ----
    alert_set = set(df_alert["acct"])
    test_set = set(df_test["acct"])

    # PSEUDO-LABELS: consensus top-K test accts from prior ensemble as positives
    pseudo_path = "/tmp/pseudo_positives_v18_top100.csv"
    pseudo_set = set()
    try:
        pseudo_df = pd.read_csv(pseudo_path)
        pseudo_set = set(pseudo_df["acct"])
        print(f"  loaded {len(pseudo_set)} pseudo-positives from {pseudo_path}")
    except Exception as e:
        print(f"  no pseudo-positives loaded: {e}")
    combined_pos = alert_set | pseudo_set

    y = np.array([1 if a in combined_pos else 0 for a in esun_accts], dtype=np.float32)
    in_test = np.array([a in test_set for a in esun_accts], dtype=bool)
    in_pseudo = np.array([a in pseudo_set for a in esun_accts], dtype=bool)
    feat_esun = feat.loc[esun_mask].reset_index(drop=True)
    active = (feat_esun["total_cnt"].values >= ACTIVITY_THRESHOLD) if "total_cnt" in feat_esun.columns else np.ones(len(esun_accts), dtype=bool)

    # Pseudo-positives included in TRAIN (even though they're in test_set)
    # so the model learns from them. They're still predicted (in test_mask).
    train_mask = ((~in_test) | in_pseudo) & active
    data["esun"].y = torch.from_numpy(y)
    data["esun"].train_mask = torch.from_numpy(train_mask)
    data["esun"].test_mask = torch.from_numpy(in_test)
    print(f"  train mask: {train_mask.sum()} ({int(y[train_mask].sum())} positives, including {len(pseudo_set)} pseudo)")
    print(f"  test mask: {in_test.sum()}")

    return data, esun_accts, edge_dim


# ============================================================================
# FraudGT Model
# ============================================================================
class FraudGT(nn.Module):
    """Heterogeneous edge-aware GNN with stacked HeteroConv layers."""
    def __init__(self, node_dim, edge_dim, metadata, hidden=HIDDEN, num_layers=NUM_LAYERS,
                 heads=NUM_HEADS, dropout=0.3):
        super().__init__()
        ntypes = metadata[0]
        self.input_proj = nn.ModuleDict({
            nt: nn.Sequential(
                nn.Linear(node_dim, hidden),
                nn.LayerNorm(hidden),
                nn.ReLU(),
                nn.Dropout(dropout),
            )
            for nt in ntypes
        })

        self.convs = nn.ModuleList()
        self.norms = nn.ModuleList()
        for _ in range(num_layers):
            conv_dict = {}
            for etype in metadata[1]:
                conv_dict[etype] = GATv2Conv(
                    in_channels=hidden,
                    out_channels=hidden // heads,
                    heads=heads,
                    edge_dim=edge_dim,
                    dropout=dropout,
                    add_self_loops=False,
                    concat=True,
                )
            self.convs.append(HeteroConv(conv_dict, aggr="sum"))
            self.norms.append(nn.ModuleDict({nt: nn.LayerNorm(hidden) for nt in ntypes}))

        self.head = nn.Sequential(
            nn.Linear(hidden, hidden),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, 1),
        )

    def forward(self, x_dict, edge_index_dict, edge_attr_dict):
        h_dict = {nt: self.input_proj[nt](x) for nt, x in x_dict.items()}
        for conv, norm in zip(self.convs, self.norms):
            new_h_dict = conv(h_dict, edge_index_dict, edge_attr_dict=edge_attr_dict)
            for nt in list(h_dict.keys()):
                if nt in new_h_dict:
                    h_dict[nt] = F.relu(norm[nt](new_h_dict[nt] + h_dict[nt]))
        return self.head(h_dict["esun"]).squeeze(-1)


# ============================================================================
# Focal Loss
# ============================================================================
def focal_loss(logits, targets, alpha=FOCAL_ALPHA, gamma=FOCAL_GAMMA):
    bce = F.binary_cross_entropy_with_logits(logits, targets, reduction="none")
    p = torch.sigmoid(logits)
    p_t = p * targets + (1 - p) * (1 - targets)
    alpha_t = alpha * targets + (1 - alpha) * (1 - targets)
    loss = alpha_t * (1 - p_t) ** gamma * bce
    return loss.mean()


# ============================================================================
# Training
# ============================================================================
def train_fold(data, train_idx, val_idx, device, metadata, edge_dim):
    model = FraudGT(
        node_dim=data["esun"].x.size(1),
        edge_dim=edge_dim,
        metadata=metadata,
    ).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=EPOCHS, eta_min=1e-5)

    train_in = ("esun", torch.tensor(train_idx, dtype=torch.long))
    val_in = ("esun", torch.tensor(val_idx, dtype=torch.long))

    train_loader = NeighborLoader(
        data, num_neighbors=NUM_NEIGHBORS, input_nodes=train_in,
        batch_size=BATCH_SIZE_TRAIN, shuffle=True,
    )
    val_loader = NeighborLoader(
        data, num_neighbors=NUM_NEIGHBORS, input_nodes=val_in,
        batch_size=BATCH_SIZE_EVAL, shuffle=False,
    )

    best_auc = -1.0
    best_state = None
    patience = EARLY_STOP_PATIENCE

    for epoch in range(1, EPOCHS + 1):
        model.train()
        t0 = time.time()
        tot_loss = 0.0
        n_b = 0
        for batch in train_loader:
            batch = batch.to(device, non_blocking=True)
            opt.zero_grad()
            logits = model(batch.x_dict, batch.edge_index_dict, batch.edge_attr_dict)
            bs = batch["esun"].batch_size
            target = batch["esun"].y[:bs]
            loss = focal_loss(logits[:bs], target)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            tot_loss += loss.item()
            n_b += 1
        sched.step()
        train_loss = tot_loss / max(n_b, 1)

        # Validation
        model.eval()
        with torch.no_grad():
            log_list, y_list = [], []
            for batch in val_loader:
                batch = batch.to(device, non_blocking=True)
                logits = model(batch.x_dict, batch.edge_index_dict, batch.edge_attr_dict)
                bs = batch["esun"].batch_size
                log_list.append(logits[:bs].cpu())
                y_list.append(batch["esun"].y[:bs].cpu())
            val_logits = torch.cat(log_list).numpy()
            val_y = torch.cat(y_list).numpy()
            try:
                auc = roc_auc_score(val_y, val_logits)
            except Exception:
                auc = 0.5
        dt = time.time() - t0
        print(f"  epoch {epoch:>2d}/{EPOCHS}  loss={train_loss:.4f}  val_auc={auc:.4f}  ({dt:.1f}s)")

        if auc > best_auc:
            best_auc = auc
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            patience = EARLY_STOP_PATIENCE
        else:
            patience -= 1
            if patience <= 0:
                print(f"  early stop @ epoch {epoch} (best AUC {best_auc:.4f})")
                break

    if best_state is not None:
        model.load_state_dict(best_state)
    return model, best_auc


@torch.no_grad()
def predict_esun(model, data, node_idx, device):
    model.eval()
    loader = NeighborLoader(
        data, num_neighbors=NUM_NEIGHBORS,
        input_nodes=("esun", torch.tensor(node_idx, dtype=torch.long)),
        batch_size=BATCH_SIZE_EVAL, shuffle=False,
    )
    preds = np.zeros(len(node_idx), dtype=np.float32)
    offset = 0
    for batch in loader:
        batch = batch.to(device, non_blocking=True)
        logits = model(batch.x_dict, batch.edge_index_dict, batch.edge_attr_dict)
        bs = batch["esun"].batch_size
        p = torch.sigmoid(logits[:bs]).cpu().numpy()
        preds[offset:offset + bs] = p
        offset += bs
    return preds


# ============================================================================
# Main
# ============================================================================
def main():
    torch.manual_seed(SEED)
    np.random.seed(SEED)

    df_txn, df_alert, df_test, feat = load_data()
    data, esun_accts, edge_dim = build_hetero_graph(df_txn, feat, df_alert, df_test)

    device = torch.device(f"cuda:{DEVICE_ID}" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    metadata = data.metadata()
    print(f"metadata: node types = {metadata[0]}")
    print(f"metadata: edge types = {len(metadata[1])} relations")

    train_idx_all = torch.where(data["esun"].train_mask)[0].cpu().numpy()
    y_train_all = data["esun"].y[train_idx_all].cpu().numpy().astype(np.int64)
    test_idx_all = torch.where(data["esun"].test_mask)[0].cpu().numpy()
    print(f"Train: {len(train_idx_all)} ({y_train_all.sum()} positives)")
    print(f"Test : {len(test_idx_all)}")

    skf = StratifiedKFold(n_splits=N_SPLITS, shuffle=True, random_state=SEED)
    oof = np.zeros(len(train_idx_all), dtype=np.float32)
    test_preds_folds = np.zeros((N_SPLITS, len(test_idx_all)), dtype=np.float32)

    for fold, (tr, va) in enumerate(skf.split(train_idx_all, y_train_all)):
        print(f"\n===== Fold {fold + 1}/{N_SPLITS} =====")
        tr_nodes = train_idx_all[tr]
        va_nodes = train_idx_all[va]
        model, best_auc = train_fold(data, tr_nodes, va_nodes, device, metadata, edge_dim)
        oof[va] = predict_esun(model, data, va_nodes, device)
        test_preds_folds[fold] = predict_esun(model, data, test_idx_all, device)
        del model
        torch.cuda.empty_cache()

    print()
    oof_auc = roc_auc_score(y_train_all, oof)
    print(f"Overall OOF AUC = {oof_auc:.4f}")

    test_blend = test_preds_folds.mean(axis=0)

    # Dynamic K from OOF F1
    order = np.argsort(-oof)
    sorted_y = y_train_all[order]
    cum_tp = np.cumsum(sorted_y)
    P = int(sorted_y.sum())
    ks = np.arange(1, len(y_train_all) + 1)
    precs = cum_tp / ks
    recs = cum_tp / max(P, 1)
    f1s = 2 * precs * recs / np.clip(precs + recs, 1e-9, None)
    best_k_train = int(np.argmax(f1s)) + 1
    best_thresh = oof[order[best_k_train - 1]]
    print(f"Train OOF best-F1 K={best_k_train}/{len(y_train_all)} (F1={f1s.max():.4f}) thresh={best_thresh:.4f}")

    # Use domain prior 5% (fraud detection base rate) as K
    K_prior = int(round(len(test_idx_all) * K_PRIOR))
    K_thresh = int((test_blend >= best_thresh).sum())
    K_final = max(K_thresh, K_prior, 50)
    K_final = min(K_final, int(len(test_idx_all) * 0.3))
    print(f"K_thresh={K_thresh}  K_prior(5%)={K_prior}  -> final K={K_final}")

    test_order = np.argsort(-test_blend)
    y_pred = np.zeros(len(test_idx_all), dtype=int)
    y_pred[test_order[:K_final]] = 1

    test_accts_in_order = esun_accts[test_idx_all]
    df_pred = pd.DataFrame({"acct": test_accts_in_order, "label": y_pred})
    df_out = df_test[["acct"]].merge(df_pred, on="acct", how="left")
    df_out["label"] = df_out["label"].fillna(0).astype(int)
    df_out.to_csv("result_gatbig_s2027.csv", index=False)
    print(f"(Finish) result.csv saved. positives={df_out['label'].sum()}")

    sdf = pd.DataFrame({"acct": test_accts_in_order, "score": test_blend})
    sdf = df_test[["acct"]].merge(sdf, on="acct", how="left").fillna(0)
    sdf.to_csv("result_gatbig_s2027_scores.csv", index=False)
    print(f"(Finish) scores saved.")

    # Save OOF predictions for training accts (for stacking)
    train_accts_in_order = esun_accts[train_idx_all]
    oof_df = pd.DataFrame({"acct": train_accts_in_order, "fraudgt_oof": oof})
    oof_df.to_csv("result_gatbig_s2027_oof.csv", index=False)
    print(f"(Finish) OOF saved: {len(oof_df)} accts")


if __name__ == "__main__":
    main()
