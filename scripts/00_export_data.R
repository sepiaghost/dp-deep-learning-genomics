# =============================================================================
# 00_export_data.R
#
# RUN THIS IN YOUR EXISTING cancer-rnaseq-analysis PROJECT (R), NOT HERE.
#
# Exports the already-processed TCGA-BRCA expression data as plain CSV
# files, restricted to the top 2,000 most variable genes -- a standard
# dimensionality-reduction step for ML on expression data, and small
# enough to train a neural network quickly on a laptop.
#
# After running this in R, copy the two CSV files it creates into this
# Python project's data/ folder.
# =============================================================================

counts_filtered  <- readRDS("data/processed/counts_filtered.rds")
sample_metadata  <- readRDS("data/processed/sample_metadata.rds")

# ---- Select top 2000 most variable genes (by variance of log-CPM) --------
library(edgeR)
logcpm <- cpm(counts_filtered, log = TRUE)
gene_vars <- apply(logcpm, 1, var)
top_genes <- names(sort(gene_vars, decreasing = TRUE))[1:2000]

expr_matrix <- t(logcpm[top_genes, ])  # samples x genes, for easy CSV/Python use

# ---- Save --------------------------------------------------------------------
dir.create("data/for_python", showWarnings = FALSE, recursive = TRUE)
write.csv(expr_matrix, "data/for_python/expression_top2000.csv", row.names = TRUE)

labels_df <- data.frame(
  sample_id = rownames(sample_metadata),
  condition = as.character(sample_metadata$condition)  # "Tumor" / "Normal"
)
write.csv(labels_df, "data/for_python/labels.csv", row.names = FALSE)

cat("Exported:\n")
cat("  data/for_python/expression_top2000.csv (", nrow(expr_matrix), "samples x", ncol(expr_matrix), "genes)\n")
cat("  data/for_python/labels.csv\n")
cat("\nCopy both files into your dp-deep-learning-genomics/data/ folder.\n")
