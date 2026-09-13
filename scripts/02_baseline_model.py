"""
02_baseline_model.py

Trains a standard (non-private) PyTorch MLP classifier -- Tumor vs. Normal
-- on the gene expression data. This is the ground-truth baseline that
03_private_training.py will be compared against, the same role
02_ground_truth_de.R played in the earlier differential-privacy project.
"""

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader
from sklearn.metrics import accuracy_score, roc_auc_score
import json
import os

torch.manual_seed(42)

X_train = np.load("data/processed/X_train.npy")
X_test = np.load("data/processed/X_test.npy")
y_train = np.load("data/processed/y_train.npy")
y_test = np.load("data/processed/y_test.npy")

n_features = X_train.shape[1]


class ExpressionClassifier(nn.Module):
    """Small feedforward network -- gene expression is tabular data, so a
    simple MLP is the appropriate architecture here, not a CNN/RNN."""

    def __init__(self, n_features):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(n_features, 64),
            nn.ReLU(),
            nn.Linear(64, 16),
            nn.ReLU(),
            nn.Linear(16, 2),
        )

    def forward(self, x):
        return self.net(x)


def make_loader(X, y, batch_size=32, shuffle=True):
    ds = TensorDataset(torch.tensor(X), torch.tensor(y))
    return DataLoader(ds, batch_size=batch_size, shuffle=shuffle)


def evaluate(model, X, y):
    model.eval()
    with torch.no_grad():
        logits = model(torch.tensor(X))
        probs = torch.softmax(logits, dim=1)[:, 1].numpy()
        preds = (probs > 0.5).astype(int)
    acc = accuracy_score(y, preds)
    auc = roc_auc_score(y, probs)
    return acc, auc


def train_baseline(epochs=20, lr=1e-3):
    model = ExpressionClassifier(n_features)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    criterion = nn.CrossEntropyLoss()
    train_loader = make_loader(X_train, y_train)

    for epoch in range(epochs):
        model.train()
        total_loss = 0.0
        for xb, yb in train_loader:
            optimizer.zero_grad()
            out = model(xb)
            loss = criterion(out, yb)
            loss.backward()
            optimizer.step()
            total_loss += loss.item()
        if (epoch + 1) % 5 == 0:
            acc, auc = evaluate(model, X_test, y_test)
            print(f"  epoch {epoch+1}/{epochs}  loss={total_loss:.3f}  test_acc={acc:.3f}  test_auc={auc:.3f}")

    return model


print("Training baseline (non-private) classifier...")
model = train_baseline()
acc, auc = evaluate(model, X_test, y_test)
print(f"\nFinal baseline (no privacy): accuracy={acc:.4f}, AUC={auc:.4f}")

os.makedirs("results", exist_ok=True)
with open("results/baseline_results.json", "w") as f:
    json.dump({"epsilon": None, "accuracy": acc, "auc": auc}, f, indent=2)

torch.save(model.state_dict(), "data/processed/baseline_model.pt")
print("\nSaved to results/baseline_results.json. Now run 03_private_training.py.")
