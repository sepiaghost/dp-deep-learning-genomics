"""
03_private_training.py

Trains the SAME classifier architecture as the baseline, but with DP-SGD
(Differentially Private Stochastic Gradient Descent) via Opacus -- the
real technique modern privacy-preserving deep learning uses in production
(the algorithm behind Apple's and Google's on-device privacy work).

HOW DP-SGD WORKS (the short version):
- Ordinary SGD computes one gradient per BATCH. DP-SGD instead computes
  gradients PER INDIVIDUAL SAMPLE, clips each one to a maximum norm (this
  bounds how much any single person's data can influence the update --
  the same sensitivity-bounding idea as the clipping step in the earlier
  differential-privacy project, just applied per-gradient instead of
  per-count), sums the clipped gradients, and adds calibrated Gaussian
  noise to the sum before applying the update.
- This gives a formal (epsilon, delta)-differential privacy guarantee for
  the TRAINED MODEL itself: no individual training sample can be reliably
  detected from the model's parameters or behavior.
- Opacus's PrivacyEngine handles the mechanics (per-sample gradient
  computation, clipping, noise calibration via privacy accounting) --
  the same role the manual Laplace mechanism implementation played in
  the earlier project, but for a much more complex object (a trained
  neural network) than a single released statistic.

Trains at several target epsilon values and records test accuracy at
each, producing the direct sequel to the privacy-utility tradeoff from
the earlier project -- this time for a trained classifier instead of
released data.
"""

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader
from sklearn.metrics import accuracy_score, roc_auc_score
from opacus import PrivacyEngine
import json
import os

torch.manual_seed(42)

X_train = np.load("data/processed/X_train.npy")
X_test = np.load("data/processed/X_test.npy")
y_train = np.load("data/processed/y_train.npy")
y_test = np.load("data/processed/y_test.npy")

n_features = X_train.shape[1]
n_train = X_train.shape[0]


class ExpressionClassifier(nn.Module):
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


def evaluate(model, X, y):
    model.eval()
    with torch.no_grad():
        logits = model(torch.tensor(X))
        probs = torch.softmax(logits, dim=1)[:, 1].numpy()
        preds = (probs > 0.5).astype(int)
    return accuracy_score(y, preds), roc_auc_score(y, probs)


def train_private(target_epsilon, epochs=20, lr=1e-3, batch_size=32,
                   max_grad_norm=1.0, delta=1e-5):
    model = ExpressionClassifier(n_features)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    criterion = nn.CrossEntropyLoss()

    ds = TensorDataset(torch.tensor(X_train), torch.tensor(y_train))
    train_loader = DataLoader(ds, batch_size=batch_size, shuffle=True)

    privacy_engine = PrivacyEngine()
    model, optimizer, train_loader = privacy_engine.make_private_with_epsilon(
        module=model,
        optimizer=optimizer,
        data_loader=train_loader,
        epochs=epochs,
        target_epsilon=target_epsilon,
        target_delta=delta,
        max_grad_norm=max_grad_norm,
    )

    for epoch in range(epochs):
        model.train()
        for xb, yb in train_loader:
            optimizer.zero_grad()
            out = model(xb)
            loss = criterion(out, yb)
            loss.backward()
            optimizer.step()

    achieved_epsilon = privacy_engine.get_epsilon(delta)
    return model, achieved_epsilon


epsilon_grid = [0.5, 1, 3, 5, 10, 20]
results = []

# Include the non-private baseline for comparison on the same plot
with open("results/baseline_results.json") as f:
    baseline = json.load(f)
results.append({"epsilon": None, "accuracy": baseline["accuracy"], "auc": baseline["auc"]})

for target_eps in epsilon_grid:
    print(f"\nTraining with target epsilon = {target_eps} ...")
    model, achieved_eps = train_private(target_eps)
    acc, auc = evaluate(model, X_test, y_test)
    print(f"  achieved epsilon={achieved_eps:.2f}  accuracy={acc:.4f}  AUC={auc:.4f}")
    results.append({"epsilon": achieved_eps, "accuracy": acc, "auc": auc})

os.makedirs("results", exist_ok=True)
with open("results/dp_sgd_tradeoff.json", "w") as f:
    json.dump(results, f, indent=2)

print("\nSaved to results/dp_sgd_tradeoff.json. Now run 04_visualization.py.")
