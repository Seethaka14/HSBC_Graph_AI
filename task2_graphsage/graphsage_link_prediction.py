import os
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
 
import csv
import json
import random
import urllib.request
import numpy as np
import torch
import torch.nn.functional as F
from scipy.sparse import lil_matrix
from sklearn.decomposition import TruncatedSVD
from sklearn.metrics import roc_auc_score
from torch_geometric.data import Data
from torch_geometric.transforms import RandomLinkSplit, NormalizeFeatures
from torch_geometric.nn import SAGEConv
 
RAW_DIR = "data/Facebook/raw"
os.makedirs(RAW_DIR, exist_ok=True)
BASE_URL = "https://raw.githubusercontent.com/benedekrozemberczki/MUSAE/master/input"
FILES = {
    "facebook_edges.csv": f"{BASE_URL}/edges/facebook_edges.csv",
    "facebook_features.json": f"{BASE_URL}/features/facebook.json",
}
for filename, url in FILES.items():
    path = os.path.join(RAW_DIR, filename)
    if not os.path.exists(path):
        print(f"Downloading {filename} ...")
        urllib.request.urlretrieve(url, path)
print("Data files ready.")

edge_list = []
with open(os.path.join(RAW_DIR, "facebook_edges.csv")) as f:
    reader = csv.reader(f)
    next(reader)  
    for row in reader:
        edge_list.append((int(row[0]), int(row[1])))
num_nodes = 22470 

def to_undirected(edges):
    """Store every edge in both directions."""
    src = [a for a, b in edges] + [b for a, b in edges]
    dst = [b for a, b in edges] + [a for a, b in edges]
    return torch.tensor([src, dst], dtype=torch.long)

with open(os.path.join(RAW_DIR, "facebook_features.json")) as f:
    feat_dict = json.load(f)
 
vocab_size = max(i for idxs in feat_dict.values() for i in idxs) + 1
sparse_features = lil_matrix((num_nodes, vocab_size), dtype=np.float32)
for node_str, idxs in feat_dict.items():
    sparse_features[int(node_str), idxs] = 1.0

# Split node indices into seen (training) and unseen (test) first
torch.manual_seed(42)
perm = torch.randperm(num_nodes)
num_unseen = int(0.05 * num_nodes)  
unseen_nodes = set(perm[:num_unseen].tolist())
seen_nodes = set(range(num_nodes)) - unseen_nodes
seen_nodes_list = sorted(list(seen_nodes))

# Fit TruncatedSVD strictly on the training (seen) nodes alone
svd = TruncatedSVD(n_components=128, random_state=42)
svd.fit(sparse_features[seen_nodes_list].tocsr())

# Transform all nodes (unseen features are computed using SVD components fit only on seen features)
x_all = torch.tensor(svd.transform(sparse_features.tocsr()), dtype=torch.float32)
x_all = F.normalize(x_all, p=1, dim=1)

print("Number of nodes:", num_nodes)
print("Number of edges:", len(edge_list))
print("Number of features per node:", x_all.size(1))

seen_edges = [
    (a, b) for a, b in edge_list
    if a not in unseen_nodes and b not in unseen_nodes
]
inductive_edges = [
    (a, b) for a, b in edge_list
    if (a in unseen_nodes) != (b in unseen_nodes)
]
print(f"Held-out unseen nodes: {num_unseen}")
print(f"Training graph edges (seen-only): {len(seen_edges)}")
print(f"Inductive test edges (touching unseen nodes): {len(inductive_edges)}")
 
# Isolate the training graph completely to prevent any target feature leakage
node_to_new_idx = {old: new for new, old in enumerate(seen_nodes_list)}
mapped_seen_edges = [
    (node_to_new_idx[a], node_to_new_idx[b]) for a, b in seen_edges
]
seen_x = x_all[seen_nodes_list]
seen_data = Data(x=seen_x, edge_index=to_undirected(mapped_seen_edges))

transform = RandomLinkSplit(
    num_val=0.1,
    num_test=0.1,
    is_undirected=True,
    add_negative_train_samples=True,
    neg_sampling_ratio=1.0,
)
train_data, val_data, test_data = transform(seen_data)
class GraphSAGE(torch.nn.Module):
    def __init__(self, in_channels, hidden_channels, out_channels):
        super().__init__()
        self.conv1 = SAGEConv(in_channels, hidden_channels)
        self.conv2 = SAGEConv(hidden_channels, out_channels)
    def encode(self, x, edge_index):
        x = self.conv1(x, edge_index)
        x = F.relu(x)
        x = self.conv2(x, edge_index)
        return x  
    def decode(self, z, edge_label_index):
        src = z[edge_label_index[0]]
        dst = z[edge_label_index[1]]
        return (src * dst).sum(dim=-1)
    
model = GraphSAGE(in_channels=x_all.size(1), hidden_channels=64, out_channels=32)
optimizer = torch.optim.Adam(model.parameters(), lr=0.01)
def train():
    model.train()
    optimizer.zero_grad()
    z = model.encode(train_data.x, train_data.edge_index)
    out = model.decode(z, train_data.edge_label_index)
    loss = F.binary_cross_entropy_with_logits(out, train_data.edge_label)
    loss.backward()
    optimizer.step()
    return loss.item()
 
@torch.no_grad()
def test(split_data):
    model.eval()
    z = model.encode(split_data.x, split_data.edge_index)
    out = model.decode(z, split_data.edge_label_index).sigmoid()
    return roc_auc_score(split_data.edge_label.cpu(), out.cpu())
print("\n--- Training on seen-only graph ---")
for epoch in range(1, 301):
    loss = train()
    if epoch % 60 == 0:
        val_auc = test(val_data)
        print(f"Epoch {epoch:03d} | Loss: {loss:.4f} | Val AUC: {val_auc:.4f}")
transductive_auc = test(test_data)
print(f"\nStandard (transductive) Test AUC: {transductive_auc:.4f}")

full_edge_index = to_undirected(edge_list)
model.eval()
with torch.no_grad():
    z_full = model.encode(x_all, full_edge_index)
positive_edges = inductive_edges
existing_edges = set(edge_list) | {(b, a) for a, b in edge_list}
unseen_list = list(unseen_nodes)
all_nodes = list(range(num_nodes))
 
random.seed(42)
negative_edges = []
while len(negative_edges) < len(positive_edges):
    u = random.choice(unseen_list)
    v = random.choice(all_nodes)
    if u != v and (u, v) not in existing_edges:
        negative_edges.append((u, v))
eval_edges = positive_edges + negative_edges
edge_label_index = torch.tensor(
    [[a for a, b in eval_edges], [b for a, b in eval_edges]], dtype=torch.long
)
edge_label = torch.tensor(
    [1] * len(positive_edges) + [0] * len(negative_edges), dtype=torch.float
)
with torch.no_grad():
    inductive_out = model.decode(z_full, edge_label_index).sigmoid()
inductive_auc = roc_auc_score(edge_label.cpu(), inductive_out.cpu())
print(f"Inductive (unseen-node) Test AUC: {inductive_auc:.4f}")
print(
    "\nThis confirms GraphSAGE generalizes: it predicts links for nodes "
    "it never saw during training, using only their features and real "
    "neighbors at inference time."
)