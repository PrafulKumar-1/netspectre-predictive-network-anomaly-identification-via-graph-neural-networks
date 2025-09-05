import torch
import torch.nn.functional as F
from torch_geometric.nn import GCNConv
from torch_geometric.data import Data
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.metrics import roc_auc_score
import matplotlib.pyplot as plt

# Generate synthetic network traffic data
def generate_synthetic_data(num_nodes=20, num_edges=50, anomaly_ratio=0.1):
    """Generates synthetic network traffic data with anomalies."""
    edge_index = torch.randint(0, num_nodes, (2, num_edges))
    x = torch.randn(num_nodes, 16)  # Node features (e.g., traffic volume, packet size)

    # Create anomaly labels (0: normal, 1: anomaly)
    num_anomalies = int(num_nodes * anomaly_ratio)
    y = torch.zeros(num_nodes, dtype=torch.long)
    anomaly_indices = np.random.choice(num_nodes, num_anomalies, replace=False)
    y[anomaly_indices] = 1

    return Data(x=x, edge_index=edge_index, y=y)

# Define the Graph Convolutional Network (GCN) model
class Net(torch.nn.Module):
    def __init__(self, num_node_features):
        super(Net, self).__init__()
        self.conv1 = GCNConv(num_node_features, 16)
        self.conv2 = GCNConv(16, 2) # Output 2 classes (normal/anomaly)

    def forward(self, data):
        x, edge_index = data.x, data.edge_index

        x = self.conv1(x, edge_index)
        x = F.relu(x)
        x = F.dropout(x, training=self.training)
        x = self.conv2(x, edge_index)

        return F.log_softmax(x, dim=1)

# Main function
def main():
    # Generate synthetic data
    data = generate_synthetic_data()

    # Split data into training and testing sets
    train_mask = torch.zeros(data.num_nodes, dtype=torch.bool)
    test_mask = torch.zeros(data.num_nodes, dtype=torch.bool)

    train_indices, test_indices = train_test_split(np.arange(data.num_nodes), test_size=0.3, stratify=data.y.numpy())

    train_mask[train_indices] = True
    test_mask[test_indices] = True

    data.train_mask = train_mask
    data.test_mask = test_mask

    # Initialize the model
    model = Net(data.num_node_features)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.01)

    # Train the model
    model.train()
    for epoch in range(200):
        optimizer.zero_grad()
        out = model(data)
        loss = F.nll_loss(out[data.train_mask], data.y[data.train_mask])
        loss.backward()
        optimizer.step()

        if epoch % 20 == 0:
            print(f'Epoch {epoch}: Loss = {loss.item()}')

    # Evaluate the model
    model.eval()
    with torch.no_grad():
        out = model(data)
        _, pred = out.max(dim=1)
        correct = float (pred[data.test_mask] == data.y[data.test_mask]).sum()
        acc = correct / data.test_mask.sum()
        print(f'Accuracy: {acc:.4f}')

        # Calculate ROC AUC score
        probabilities = torch.exp(out[data.test_mask])[:, 1].numpy() # Probability of being an anomaly
        auc_score = roc_auc_score(data.y[data.test_mask].numpy(), probabilities)
        print(f'ROC AUC Score: {auc_score:.4f}')

        # Visualize predictions (optional)
        plt.figure(figsize=(8, 6))
        plt.scatter(test_indices, data.y[test_indices].numpy(), label='True Labels', marker='o')
        plt.scatter(test_indices, pred[test_indices].numpy(), label='Predicted Labels', marker='x')
        plt.xlabel('Node Index (Test Set)')
        plt.ylabel('Anomaly (1) / Normal (0)')
        plt.title('Anomaly Detection Results')
        plt.legend()
        plt.show()

if __name__ == "__main__":
    main()