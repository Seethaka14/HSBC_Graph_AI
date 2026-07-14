 
import os
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
 
import pandas as pd
import numpy as np
import torch
import torch.nn.functional as F
from sklearn.metrics import roc_auc_score, precision_score, recall_score, f1_score
from torch_geometric.data import HeteroData
from torch_geometric.nn import GATConv, HeteroConv
torch.manual_seed(42)
np.random.seed(42)
 
DATA_DIR = "data/elliptic"

print("Loading transaction data...")
tx_features = pd.read_csv(os.path.join(DATA_DIR, "elliptic_txs_features.csv"), header=None)
tx_features.columns = ["txId", "time_step"] + [f"tx_feat_{i}" for i in range(165)]
 
tx_classes = pd.read_csv(os.path.join(DATA_DIR, "elliptic_txs_classes.csv"))
tx_class_map = dict(zip(tx_classes["txId"], tx_classes["class"]))
 
tx_id_to_idx = {tx: i for i, tx in enumerate(tx_features["txId"])}
num_tx = len(tx_features)
tx_x = torch.tensor(
    tx_features.drop(columns=["txId"]).values, dtype=torch.float32
)
print(f"Transactions: {num_tx}")

print("Loading wallet data...")
wallets_features = pd.read_csv(os.path.join(DATA_DIR, "wallets_features.csv"))
wallets_classes = pd.read_csv(os.path.join(DATA_DIR, "wallets_classes.csv"))
wallet_feature_cols = [c for c in wallets_features.columns if c not in ("address", "Time step")]
wallets_agg = wallets_features.groupby("address")[wallet_feature_cols].mean().reset_index()
wallets_agg = wallets_agg.merge(wallets_classes, on="address", how="left")
wallets_agg["class"] = wallets_agg["class"].fillna(3)
wallet_addr_to_idx = {addr: i for i, addr in enumerate(wallets_agg["address"])}
num_wallets = len(wallets_agg)
wallet_x = torch.tensor(wallets_agg[wallet_feature_cols].values, dtype=torch.float32)
wallet_x = torch.nan_to_num(wallet_x, nan=0.0)  # some aggregated stats can be NaN
wallet_x = (wallet_x - wallet_x.mean(dim=0, keepdim=True)) / (wallet_x.std(dim=0, keepdim=True) + 1e-6)
wallet_y = torch.tensor(
    wallets_agg["class"].map({1: 1, 2: 0, 3: -1}).fillna(-1).values, dtype=torch.long
)
 
print(f"Wallets: {num_wallets}")
print(f"Wallet labels -> illicit: {(wallet_y==1).sum().item()}, "
      f"licit: {(wallet_y==0).sum().item()}, unknown: {(wallet_y==-1).sum().item()}")

print("Loading edges...")
addrtx = pd.read_csv(os.path.join(DATA_DIR, "AddrTx_edgelist.csv"))  
txaddr = pd.read_csv(os.path.join(DATA_DIR, "TxAddr_edgelist.csv"))  
addrtx = addrtx[addrtx["input_address"].isin(wallet_addr_to_idx) & addrtx["txId"].isin(tx_id_to_idx)]
txaddr = txaddr[txaddr["txId"].isin(tx_id_to_idx) & txaddr["output_address"].isin(wallet_addr_to_idx)]
 
sender_wallet_idx = torch.tensor(addrtx["input_address"].map(wallet_addr_to_idx).values, dtype=torch.long)
sender_tx_idx = torch.tensor(addrtx["txId"].map(tx_id_to_idx).values, dtype=torch.long)
 
receiver_tx_idx = torch.tensor(txaddr["txId"].map(tx_id_to_idx).values, dtype=torch.long)
receiver_wallet_idx = torch.tensor(txaddr["output_address"].map(wallet_addr_to_idx).values, dtype=torch.long)
 
print(f"Wallet->Transaction edges: {len(sender_wallet_idx)}")
print(f"Transaction->Wallet edges: {len(receiver_tx_idx)}")

data = HeteroData()
data["wallet"].x = wallet_x
data["wallet"].y = wallet_y
data["transaction"].x = tx_x
data["wallet", "sends", "transaction"].edge_index = torch.stack([sender_wallet_idx, sender_tx_idx])
data["transaction", "rev_sends", "wallet"].edge_index = torch.stack([sender_tx_idx, sender_wallet_idx])
data["transaction", "sends_to", "wallet"].edge_index = torch.stack([receiver_tx_idx, receiver_wallet_idx])
data["wallet", "rev_sends_to", "transaction"].edge_index = torch.stack([receiver_wallet_idx, receiver_tx_idx])
 
print("\nGraph structure:")
print(data)
labeled_idx = (wallet_y != -1).nonzero(as_tuple=True)[0]
labeled_idx = labeled_idx[torch.randperm(len(labeled_idx))]
n_train = int(0.6 * len(labeled_idx))
n_val = int(0.2 * len(labeled_idx))
train_idx = labeled_idx[:n_train]
val_idx = labeled_idx[n_train:n_train + n_val]
test_idx = labeled_idx[n_train + n_val:]
print(f"\nLabeled wallets: {len(labeled_idx)} "
      f"(train {len(train_idx)}, val {len(val_idx)}, test {len(test_idx)})")

class HeteroGAT(torch.nn.Module):
    def __init__(self, hidden=32, heads=2):
        super().__init__()
        self.conv1 = HeteroConv({
            ("wallet", "sends", "transaction"): GATConv((-1, -1), hidden, heads=heads, add_self_loops=False),
            ("transaction", "rev_sends", "wallet"): GATConv((-1, -1), hidden, heads=heads, add_self_loops=False),
            ("transaction", "sends_to", "wallet"): GATConv((-1, -1), hidden, heads=heads, add_self_loops=False),
            ("wallet", "rev_sends_to", "transaction"): GATConv((-1, -1), hidden, heads=heads, add_self_loops=False),
        }, aggr="sum")
        self.conv2_rev_sends = GATConv((-1, -1), hidden, heads=1, add_self_loops=False)
        self.conv2_sends_to = GATConv((-1, -1), hidden, heads=1, add_self_loops=False)
        self.classifier = torch.nn.Linear(hidden * 2, 1)
    def forward(self, x_dict, edge_index_dict, return_attention=False):
        x_dict = self.conv1(x_dict, edge_index_dict)
        x_dict = {k: F.relu(v) for k, v in x_dict.items()}
 
        out_a, (attn_edges, attn_weights) = self.conv2_rev_sends(
            (x_dict["transaction"], x_dict["wallet"]),
            edge_index_dict[("transaction", "rev_sends", "wallet")],
            return_attention_weights=True,
        )
        out_b = self.conv2_sends_to(
            (x_dict["transaction"], x_dict["wallet"]),
            edge_index_dict[("transaction", "sends_to", "wallet")],
        )
        wallet_embeddings = torch.cat([out_a, out_b], dim=-1)
        logits = self.classifier(wallet_embeddings).squeeze(-1)
        if return_attention:
            return logits, (attn_edges, attn_weights)
        return logits

model = HeteroGAT(hidden=16, heads=1)
optimizer = torch.optim.Adam(model.parameters(), lr=0.005, weight_decay=1e-4)
y_float = wallet_y.float()

num_illicit_train = (wallet_y[train_idx] == 1).sum().item()
num_licit_train = (wallet_y[train_idx] == 0).sum().item()
pos_weight = torch.tensor([num_licit_train / max(num_illicit_train, 1)])
print(f"\nClass imbalance in training set: {num_licit_train} licit vs {num_illicit_train} illicit "
      f"-> loss weighted accordingly (pos_weight={pos_weight.item():.1f})")
 
def train():
    model.train()
    optimizer.zero_grad()
    out = model(data.x_dict, data.edge_index_dict)
    loss = F.binary_cross_entropy_with_logits(out[train_idx], y_float[train_idx], pos_weight=pos_weight)
    loss.backward()
    optimizer.step()
    return loss.item()
 
@torch.no_grad()
def evaluate(node_idx):
    model.eval()
    out = model(data.x_dict, data.edge_index_dict)
    probs = torch.sigmoid(out[node_idx]).numpy()
    true = y_float[node_idx].numpy()
    preds = (probs > 0.5).astype(int)
    return {
        "auc": roc_auc_score(true, probs),
        "precision": precision_score(true, preds, zero_division=0),
        "recall": recall_score(true, preds, zero_division=0),
        "f1": f1_score(true, preds, zero_division=0),
    }

naive_preds = np.zeros(len(test_idx))
naive_true = y_float[test_idx].numpy()
naive_accuracy = (naive_preds == naive_true).mean()
print(f"\nNaive baseline (always predict 'not fraud'): "
      f"{naive_accuracy*100:.1f}% accuracy, but 0% recall - it misses every real fraud case.")

print("\n--- Training ---")
for epoch in range(1, 101):
    loss = train()
    if epoch % 20 == 0:
        metrics = evaluate(val_idx)
        print(f"Epoch {epoch:03d} | Loss: {loss:.4f} | "
              f"Val AUC: {metrics['auc']:.4f} | Precision: {metrics['precision']:.4f} | "
              f"Recall: {metrics['recall']:.4f} | F1: {metrics['f1']:.4f}")
 
test_metrics = evaluate(test_idx)
print(f"\nFinal Test Results:")
print(f"  AUC:       {test_metrics['auc']:.4f}")
print(f"  Precision: {test_metrics['precision']:.4f}")
print(f"  Recall:    {test_metrics['recall']:.4f}  (fraction of real fraud wallets caught)")
print(f"  F1:        {test_metrics['f1']:.4f}")
print(f"  (compare to the naive baseline's 0% recall above)")

model.eval()
with torch.no_grad():
    _, (attn_edges, attn_weights) = model(data.x_dict, data.edge_index_dict, return_attention=True)
 
test_fraud_wallets = [i.item() for i in test_idx if wallet_y[i] == 1]
if test_fraud_wallets:
    sample_wallet = test_fraud_wallets[0]
    mask = attn_edges[1] == sample_wallet
    txn_neighbors = attn_edges[0][mask]
    weights = attn_weights[mask].squeeze(-1)
    print(f"\nAttention inspection for fraud wallet #{sample_wallet}:")
    if len(weights) > 0:
        top = torch.argsort(-weights)[:5]
        print(f"This wallet received money from {len(txn_neighbors)} transactions. "
              f"Top transactions by learned attention weight:")
        for i in top:
            print(f"  Transaction #{txn_neighbors[i].item()} -> attention weight: {weights[i].item():.4f}")
        print(
            "A weight close to 1.0 means the model relies almost entirely on that one "
            "transaction to judge this wallet - exactly the targeted reasoning attention "
            "mechanisms are designed to provide."
        )
    else:
        print("(This wallet had no incoming transactions in this split to inspect.)")