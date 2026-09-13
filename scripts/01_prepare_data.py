"""
01_prepare_data.py

Loads the exported TCGA-BRCA expression data, normalizes it (CPM + log2),
selects the top 2000 most variable genes, splits into train/test sets,
and standardizes features. Saves everything as .npy arrays so the next
scripts don't need to redo this.
"""

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
import os

# ---- Load raw exports from R (genes as rows, samples as columns) ----------
counts = pd.read_csv("data/dp_sgd_data/expression_counts.csv", index_col=0)
labels_df = pd.read_csv("data/dp_sgd_data/sample_labels.csv")

# Transpose so samples are rows, genes are columns
expr = counts.T
expr.index = expr.index.str.strip()
labels_df["barcode"] = labels_df["barcode"].str.strip()

# Align order (defensive -- should already match, but don't assume)
labels_df = labels_df.set_index("barcode").loc[expr.index]
y = (labels_df["label"] == "tumor").astype(int).values  # 1 = Tumor, 0 = Normal

print(f"Loaded {expr.shape[0]} samples x {expr.shape[1]} genes")
print(f"Class balance: {y.sum()} Tumor, {(1 - y).sum()} Normal")

# ---- Normalize: CPM then log2(x + 1) ---------------------------------------
lib_sizes = expr.sum(axis=1)
cpm = expr.div(lib_sizes, axis=0) * 1e6
log_cpm = np.log2(cpm + 1)

# ---- Select top 2000 most variable genes -----------------------------------
gene_variance = log_cpm.var(axis=0)
top_genes = gene_variance.sort_values(ascending=False).head(2000).index
X = log_cpm[top_genes].values

print(f"Reduced to top {X.shape[1]} most variable genes")

# ---- Train/test split (stratified, fixed seed for reproducibility) --------
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, stratify=y, random_state=42
)

# ---- Standardize features (fit on train only, to avoid leakage) -----------
scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

os.makedirs("data/processed", exist_ok=True)
np.save("data/processed/X_train.npy", X_train.astype(np.float32))
np.save("data/processed/X_test.npy", X_test.astype(np.float32))
np.save("data/processed/y_train.npy", y_train.astype(np.int64))
np.save("data/processed/y_test.npy", y_test.astype(np.int64))

# Save which genes were kept, for later interpretability
pd.Series(top_genes).to_csv("data/processed/selected_genes.csv", index=False)

print(f"\nTrain: {X_train.shape[0]} samples | Test: {X_test.shape[0]} samples")
print("Saved to data/processed/. Now run 02_baseline_model.py.")