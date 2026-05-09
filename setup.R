# R package setup for GBM-PAM analysis
# Run once: Rscript setup.R
#
# Tested with R 4.4.2.

# Bootstrap BiocManager
if (!requireNamespace("BiocManager", quietly = TRUE)) {
  install.packages("BiocManager", repos = "https://cloud.r-project.org")
}

# CRAN packages
cran_pkgs <- c("Seurat", "remotes")
for (pkg in cran_pkgs) {
  if (!requireNamespace(pkg, quietly = TRUE)) {
    install.packages(pkg, repos = "https://cloud.r-project.org")
  }
}

# Bioconductor packages
bioc_pkgs <- c(
  "infercnv",                # InferCNV.R
  "SingleCellExperiment",    # InferCNV.R
  "BiocParallel",            # InferCNV.R parallelization
  "clusterProfiler",         # clusterprofiler.R
  "org.Mm.eg.db",            # mouse gene annotation
  "org.Hs.eg.db",            # human gene annotation
  "enrichplot"               # clusterProfiler visualization
)
BiocManager::install(bioc_pkgs, update = FALSE, ask = FALSE)

# GitHub-only packages
if (!requireNamespace("spacexr", quietly = TRUE)) {
  remotes::install_github("dmcable/spacexr", build_vignettes = FALSE)
}

cat("\n*** R setup complete ***\n")
