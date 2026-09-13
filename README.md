# Differentially Private Deep Learning for Cancer Classification

## Overview

This project trains a neural network to classify tumor vs. normal tissue
from gene expression data, then trains the *same* architecture with
**DP-SGD** (Differentially Private Stochastic Gradient Descent) — the
real technique behind production privacy-preserving machine learning
(the algorithm underlying Apple's and Google's on-device privacy work) —
and measures how much classification accuracy survives across a range of
formal privacy guarantees.

This is the direct sequel to an earlier project applying differential
privacy directly to released genomic data
([genomic-privacy-analysis](https://github.com/sepiaghost/genomic-privacy-analysis)).
That project noised raw data before analysis; this one instead protects a
**trained model**, which is architecturally the more common real-world
setting — the data itself stays put, but the model built from it must not
leak whether any individual was in the training set.

## Why this project

Bringing together three threads from my broader portfolio: real genomic
data (the TCGA-BRCA cohort from an earlier RNA-seq project), formal
differential privacy (an earlier project implementing the Laplace
mechanism), and deep learning applied to biological data. This project is
the connective piece across all three.

A fourth portfolio project applying **DP-SGD** (Differentially Private Stochastic
Gradient Descent) to a real-world genomics classification task, tying together
gene expression analysis, applied cybersecurity/privacy engineering, and deep
learning. This project builds directly on an earlier differential-privacy
project on genomic data, extending the same core idea — bounding how much any
single individual's data can influence an output — from a single released
statistic to a full trained neural network.

## Motivation

Genomic data is uniquely re-identifiable: even aggregated or de-identified
gene expression profiles can sometimes be linked back to individuals. This
makes healthcare and genomics one of the most important real-world domains
for differential privacy. This project asks a practical question: **how much
classification accuracy do you actually give up to get a formal, mathematical
privacy guarantee on a trained cancer classifier?**

## Data

- **Source:** TCGA-BRCA (The Cancer Genome Atlas, Breast Cancer cohort) via `TCGAbiolinks`
- **Samples:** 1,231 total (1,118 tumor, 113 normal)
- **Features:** RNA-seq gene expression, STAR-Counts workflow, reduced from
  60,660 genes to the top 2,000 most variable genes after CPM + log2 normalization

## Method

1. **`00_export_data.R`** — Downloads and assembles the TCGA-BRCA cohort via
   `TCGAbiolinks::GDCquery`/`GDCprepare`, exports raw counts and sample labels.
2. **`01_prepare_data.py`** — Normalizes (CPM, log2), selects the top 2,000
   most variable genes, does a stratified train/test split (80/20), and
   standardizes features.
3. **`02_baseline_model.py`** — Trains a standard (non-private) feedforward
   neural network (MLP: 2000 → 64 → 16 → 2) as a ground-truth baseline.
4. **`03_private_training.py`** — Retrains the same architecture with DP-SGD
   via [Opacus](https://opacus.ai/), sweeping across six target privacy
   budgets (ε = 0.5, 1, 3, 5, 10, 20).
5. **`04_visualization.py`** — Plots the accuracy/AUC-vs-epsilon tradeoff
   curve against the non-private baseline.

### How DP-SGD works (short version)

Ordinary SGD computes one gradient per batch. DP-SGD instead computes a
gradient **per individual training sample**, clips each one to a maximum
norm (bounding how much any one person's data can influence the model
update), sums the clipped gradients, and adds calibrated Gaussian noise
before applying the update. This gives a formal (ε, δ)-differential privacy
guarantee on the trained model itself — no individual training sample can
be reliably detected from the model's parameters or behavior.

## Results

| Epsilon (ε) | Accuracy | AUC |
|---|---|---|
| Non-private baseline | 0.9879 | 0.9979 |
| 0.5 | 0.988 | 0.997 |
| 1.0 | 0.988 | 0.999 |
| 3.0 | 0.996 | 0.998 |
| 5.0 | 0.996 | 0.998 |
| 10.0 | 0.992 | 0.999 |
| 20.0 | 0.996 | 0.998 |

![DP-SGD Privacy-Utility Tradeoff](figures/dp_sgd_tradeoff.png)

### Interpretation

The headline finding here is **not** a clean, monotonic "more privacy costs
more accuracy" curve — the accuracy line fluctuates non-monotonically across
the epsilon sweep rather than climbing smoothly. Two things likely explain this:

- **Run-to-run training variance.** Each epsilon value corresponds to a
  separate training run with its own noise injection and mini-batch
  shuffling, so some fluctuation between runs is expected independent of
  epsilon itself.
- **Small test set.** With only 247 test samples, each ~0.4% change in
  accuracy corresponds to roughly one sample flipping label — so several of
  these "dips" are likely single-sample noise rather than a genuine privacy
  effect.

What's more robust is the **AUC**, which stays consistently high (~0.998)
across the *entire* epsilon range, including the tightest budget tested
(ε = 0.5). This suggests that for this dataset and architecture, DP-SGD
preserves near-baseline discriminative power even under strong privacy
constraints — a genuinely encouraging result for applying formal privacy
guarantees to real clinical genomic classifiers.

**Future work:** average results over multiple random seeds per epsilon
value to separate genuine privacy-driven effects from training variance,
and test on a larger/more balanced held-out set.

## Reproducing this project

```bash
# 1. Export and prepare TCGA-BRCA data (run in R/RStudio)
Rscript scripts/00_export_data.R

# 2. Install Python dependencies
pip install -r requirements.txt

# 3. Run the pipeline
python scripts/01_prepare_data.py
python scripts/02_baseline_model.py
python scripts/03_private_training.py
python scripts/04_visualization.py
```

## Tech stack

- **R:** TCGAbiolinks, SummarizedExperiment
- **Python:** PyTorch, Opacus, scikit-learn, pandas, numpy, matplotlib

## Background

This project extends an earlier portfolio project applying differential
privacy (via a manual Laplace mechanism) to genomic data sharing, moving
from privatizing a single released statistic to privatizing an entire
trained deep learning model — reflecting how modern production systems
(e.g., Apple's and Google's on-device privacy work) apply DP-SGD at scale.