#!/usr/bin/env Rscript
# InferCNV Analysis - Updated Version

# Get command line arguments
args <- commandArgs(trailingOnly = TRUE)
if (length(args) < 3) {
  stop("Usage: InferCNV.R <cnv_dir> <group> <gene_order_file>")
}
cnv_dir <- args[1]
group <- args[2]
gene_order_file <- args[3]

cat(paste0("Arguments received:\n"))
cat(paste0("cnv_dir: ", cnv_dir, "\n"))
cat(paste0("group: ", group, "\n"))
cat(paste0("gene_order_file: ", gene_order_file, "\n"))

# Get thread settings from environment variables
n_threads <- as.integer(Sys.getenv("OMP_NUM_THREADS", "1"))
Sys.setenv(OMP_NUM_THREADS=n_threads)
Sys.setenv(MKL_NUM_THREADS=n_threads)
Sys.setenv(OPENBLAS_NUM_THREADS=n_threads)
Sys.setenv(OPENMP_NUM_THREADS=n_threads)
options(bitmapType = 'cairo')

# Setup logging
group_dir <- file.path(cnv_dir, paste0("InferCNV_", group))
log_file <- file.path(group_dir, paste0(group, "_infercnv_log.txt"))
sink(log_file, split = TRUE)

cat("=== InferCNV Analysis Log for group:", group, "===\n")
cat("Start time:", format(Sys.time(), "%Y-%m-%d %H:%M:%S"), "\n")
cat(paste0("InferCNV running with ", n_threads, " threads\n"))

if (n_threads > 1) {
  if (requireNamespace("BiocParallel", quietly = TRUE)) {
    library(BiocParallel)
    register(MulticoreParam(workers = n_threads))
    cat("BiocParallel configured for parallel processing\n")
  } else {
    cat("BiocParallel not available, but environment variables set for threading\n")
  }
}

# Load libraries
library(Seurat)
library(infercnv)
library(SingleCellExperiment)

# Set working directory
setwd(cnv_dir)

# Define file names for this group
tsv_file <- file.path(group_dir, paste0(group, ".tsv"))
annotation_file <- file.path(group_dir, paste0(group, "_annotation.tsv"))
output_dir <- file.path(group_dir, "output")
cat("Output directory:", output_dir, "\n")

# Check that required files exist
if (!file.exists(tsv_file) || !file.exists(annotation_file)) {
  cat(paste0("Skipping group ", group, " due to missing files.\n"))
  quit(status = 1)
}

# Create the InferCNV object for this group
infercnv_obj <- CreateInfercnvObject(
    raw_counts_matrix = tsv_file,
    annotations_file = annotation_file,
    gene_order_file = gene_order_file,
    delim = "\t",
    ref_group_names = c("ref")
  )

# Run InferCNV analysis
tryCatch({
  infercnv_obj <- infercnv::run(
    infercnv_obj,
    cutoff = 0.1,
    out_dir = output_dir,
    cluster_by_groups = TRUE,
    denoise = TRUE,
    HMM = TRUE,
    num_threads = n_threads
  )
  
  cat(paste0("InferCNV analysis completed for ", group, " using ", n_threads, " threads\n"))
}, error = function(e) {
  cat(paste0("Error running InferCNV for ", group, ": ", e$message, "\n"))
  quit(status = 1)
})

cat(paste0("\n ********* InferCNV analysis completed for: ", group, " ********* \n\n\n"))

# Extract and save results 
if (dir.exists(output_dir)) {
  # Identify the infercnv_obj file
  infercnv_obj_file <- file.path(output_dir, "run.final.infercnv_obj")
  
  if (file.exists(infercnv_obj_file)) {    
    
    # Extract the final processed matrix
    output_matrix <- infercnv_obj@expr.data

    # Extract heatmap cell order from observation groupings file
    groupings_file <- file.path(output_dir, "infercnv.observation_groupings.txt")
    if (file.exists(groupings_file)) {
      groupings <- read.table(groupings_file, sep="\t", skip=1, stringsAsFactors=FALSE)
      split_data <- strsplit(groupings$V1, " ")
      obs_cells_heatmap_order <- sapply(split_data, function(x) x[1])
      
      # Get reference cells (not reordered in heatmap)
      all_cells <- colnames(output_matrix)
      ref_cells <- setdiff(all_cells, obs_cells_heatmap_order)
      
      # Combine: observation cells (heatmap order) + reference cells
      heatmap_cell_order <- c(obs_cells_heatmap_order, ref_cells)
      output_matrix_reordered <- output_matrix[, heatmap_cell_order]
      cat("Cell order successfully extracted from groupings file\n")
    } else {
      cat("Warning: observation groupings file not found\n")
      output_matrix_reordered <- output_matrix
      heatmap_cell_order <- colnames(output_matrix)
    }

    # Save the final matrix
    final_output <- as.data.frame(t(output_matrix_reordered))
    output_csv <- file.path(group_dir, paste0(group, "_output.csv"))
    write.csv(final_output, file = output_csv, row.names = TRUE)
    
    cat(paste0("Matrix exported for ", group, " in heatmap order to: ", output_csv, "\n"))
    cat(paste0("\n ********* Matrix export completed! ********* \n\n\n"))
    
  } else {
    cat("InferCNV object not found in directory:", output_dir, "\n")
    cat("\n ********* Matrix export FAILED! ********* \n\n\n")
  }
} else {
  cat("Output directory not found:", output_dir, "\n")
  cat("\n ********* Matrix export FAILED! ********* \n\n\n")
}

# End logging 
cat("\nEnd time:", format(Sys.time(), "%Y-%m-%d %H:%M:%S"), "\n")
cat("\nGroup", group, "Log saved to:", log_file, "\n")
cat("=== Log End ===\n") 
sink() 
