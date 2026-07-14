import os
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
 
import torch
import torch.nn.functional as F
from torch_geometric.datasets import Planetoid
from torch_geometric.nn import GCNConv
from torch_geometric.utils import homophily
dataset = Planetoid(root="data/Cora", name="Cora")
data = dataset[0]
print("Number of nodes:", data.num_nodes)
print("Number of edges:", data.num_edges)
print("Number of features per node:", dataset.num_features)
print("Number of classes:", dataset.num_classes)

# Calculate and print the homophily ratio of the graph
homo_ratio = homophily(data.edge_index, data.y)
print(f"Graph Homophily Ratio: {homo_ratio:.4f}")

class GCN(torch.nn.Module):
    def __init__(self, in_channels, hidden_channels, out_channels):
        super().__init__()
        self.conv1 = GCNConv(in_channels, hidden_channels)
        self.conv2 = GCNConv(hidden_channels, out_channels)
    def forward(self, x, edge_index):
        x = self.conv1(x, edge_index)
        x = F.relu(x)
        x = F.dropout(x, p=0.5, training=self.training)
 
        x = self.conv2(x, edge_index)
        return x
    
model = GCN(
    in_channels=dataset.num_features,
    hidden_channels=64,
    out_channels=dataset.num_classes,
)
optimizer = torch.optim.Adam(model.parameters(), lr=0.01, weight_decay=5e-4)
def train():
    model.train()
    optimizer.zero_grad()
    out = model(data.x, data.edge_index)
    loss = F.cross_entropy(out[data.train_mask], data.y[data.train_mask])
    loss.backward()
    optimizer.step()
    return loss.item()

@torch.no_grad()
def test():
    model.eval()
    out = model(data.x, data.edge_index)
    pred = out.argmax(dim=1)  # predicted class per node
    accs = []
    for mask in [data.train_mask, data.val_mask, data.test_mask]:
        correct = (pred[mask] == data.y[mask]).sum()
        accs.append(int(correct) / int(mask.sum()))
    return accs  # [train_acc, val_acc, test_acc]
for epoch in range(1, 101):
    loss = train()
    if epoch % 10 == 0:
        train_acc, val_acc, test_acc = test()
        print(
            f"Epoch {epoch:03d} | Loss: {loss:.4f} | "
            f"Train Acc: {train_acc:.4f} | Val Acc: {val_acc:.4f} | Test Acc: {test_acc:.4f}"
        )
train_acc, val_acc, test_acc = test()
print(f"\nFinal Test Accuracy: {test_acc:.4f}")