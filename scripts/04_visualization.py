"""
04_visualization.py

Produces the headline figure: accuracy/AUC vs. epsilon for the
differentially private classifier, with the non-private baseline marked
for comparison -- the direct sequel to the privacy-utility tradeoff plot
from the earlier (non-deep-learning) differential privacy project.
"""

import json
import matplotlib.pyplot as plt
import os

with open("results/dp_sgd_tradeoff.json") as f:
    results = json.load(f)

baseline = [r for r in results if r["epsilon"] is None][0]
private_results = sorted([r for r in results if r["epsilon"] is not None], key=lambda r: r["epsilon"])

epsilons = [r["epsilon"] for r in private_results]
accuracies = [r["accuracy"] for r in private_results]
aucs = [r["auc"] for r in private_results]

os.makedirs("figures", exist_ok=True)

fig, ax = plt.subplots(figsize=(8, 5))
ax.plot(epsilons, accuracies, "o-", color="#2C6E9E", label="Accuracy (DP-SGD)", linewidth=2)
ax.plot(epsilons, aucs, "o--", color="#B4483C", label="AUC (DP-SGD)", linewidth=2)
ax.axhline(baseline["accuracy"], color="#2C6E9E", linestyle=":", alpha=0.6,
           label=f"Non-private accuracy ({baseline['accuracy']:.3f})")
ax.axhline(baseline["auc"], color="#B4483C", linestyle=":", alpha=0.4,
           label=f"Non-private AUC ({baseline['auc']:.3f})")
ax.set_xscale("log")
ax.set_xlabel("Epsilon (privacy budget, log scale) \u2014 smaller = more private")
ax.set_ylabel("Score")
ax.set_title("DP-SGD Privacy-Utility Tradeoff: Tumor vs. Normal Classifier")
ax.legend(loc="lower right", fontsize=9)
ax.grid(alpha=0.3)
fig.tight_layout()
fig.savefig("figures/dp_sgd_tradeoff.png", dpi=150)

print("Figure saved: figures/dp_sgd_tradeoff.png")
print("\n=== Project complete ===")
