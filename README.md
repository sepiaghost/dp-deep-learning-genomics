# Differentially Private Deep Learning for Cancer Classification

> **Read this first.** Tumor vs. normal turned out to be too easy to show what
> privacy costs: the non-private model is already near-perfect, so DP-SGD has
> almost nothing to lose. The follow-up,
> [dp-subtype-fairness](https://github.com/sepiaghost/dp-subtype-fairness),
> asks the harder question (four PAM50 subtypes, 10 splits) and finds that the
> rare subtypes pay most of the cost. See also *Known issues* below.

## Overview

This project trains a neural network to classify tumor vs. normal tissue
from gene expression data, then trains the *same* architecture with
**DP-SGD** (Differentially Private Stochastic Gradient Descent), the
standard algorithm for training neural networks with differential privacy
(Abadi et al., 2016), and measures how much classification accuracy survives across a range of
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

1. **`00_export_data.R`** — Run inside the RNA-seq project; reads its
   processed TCGA-BRCA counts and exports them for Python (see *Known issues*:
   this script does not yet match what `01_prepare_data.py` expects).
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
guarantee on the trained model itself: it bounds how much the model's
parameters or behavior can reveal about whether any one sample was in the
training set. The bound gets weaker as ε grows.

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

The **AUC** stays near 0.998 across the whole range, including ε = 0.5.
That should not be read as "DP-SGD costs almost nothing". Tumor and normal
tissue differ so much in expression that the non-private model is already
near-perfect, so the task leaves no room to see a cost. This experiment
cannot tell a cheap privacy guarantee apart from an easy task. The follow-up
project uses a harder task for exactly this reason.

**Future work:** average results over multiple random seeds per epsilon
value to separate genuine privacy-driven effects from training variance,
and test on a larger/more balanced held-out set.

## Known issues

- **Possible patient overlap between train and test.** `01_prepare_data.py`
  splits by sample barcode. In TCGA, most Solid Tissue Normal samples come
  from patients who also have a Primary Tumor sample, so one patient's tumor
  can land in training and their normal in test (or the reverse). Splitting
  by patient (the first 12 characters of the barcode, e.g. with
  `GroupShuffleSplit`) would rule this out. This has not been checked yet,
  and the results above have not been re-run with a patient-level split.
- **Gene selection uses all samples.** The 2,000 most variable genes are
  chosen before the train/test split and are not charged to the privacy
  budget. The selection is unsupervised (it does not use labels), but it
  still uses test and training data.
- **The export script does not match the pipeline.** `00_export_data.R`
  writes `data/for_python/expression_top2000.csv` (already log-CPM) and
  `labels.csv` with `sample_id`/`condition` columns, while
  `01_prepare_data.py` reads raw counts from
  `data/dp_sgd_data/expression_counts.csv` and `sample_labels.csv` with
  `barcode`/`label` columns. The script that produced the data used here
  still needs to be added.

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
from privatizing a single released statistic to privatizing a trained
deep learning model.

## Reference

Abadi, M., Chu, A., Goodfellow, I., McMahan, H. B., Mironov, I., Talwar, K.,
Zhang, L. (2016). Deep Learning with Differential Privacy. ACM CCS.
