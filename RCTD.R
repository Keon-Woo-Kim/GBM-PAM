args <- commandArgs(trailingOnly = TRUE)
ts <- function() format(Sys.time(), "[%Y-%m-%d %H:%M:%S]")
ref_counts_path   <- args[1]
ref_meta_path     <- args[2]
query_counts_path <- args[3]
result_dir        <- args[4]
label_key         <- args[5]
max_cores         <- as.integer(args[6])

suppressPackageStartupMessages(library(spacexr))
suppressPackageStartupMessages(library(doParallel))
set.seed(0)

cat(ts(), "[RCTD] Loading reference counts...\n")
ref_counts <- read.csv(ref_counts_path, row.names=1, check.names=FALSE)
ref_counts <- as.matrix(ref_counts)
storage.mode(ref_counts) <- "integer"

ref_meta <- read.csv(ref_meta_path, row.names=1, check.names=FALSE)
cell_types <- factor(ref_meta[[label_key]])
names(cell_types) <- rownames(ref_meta)
nUMI_ref <- colSums(ref_counts)
names(nUMI_ref) <- colnames(ref_counts)

cat(ts(), "[RCTD] Building Reference object...\n")
reference <- Reference(ref_counts, cell_types, nUMI_ref)

cat(ts(), "[RCTD] Loading query (doublet) counts...\n")
query_counts <- read.csv(query_counts_path, row.names=1, check.names=FALSE)
query_counts <- as.matrix(query_counts)
storage.mode(query_counts) <- "integer"
nUMI_query <- colSums(query_counts)
names(nUMI_query) <- colnames(query_counts)

coords <- data.frame(
    x = seq_len(ncol(query_counts)),
    y = rep(1, ncol(query_counts)),
    row.names = colnames(query_counts)
)

cat(ts(), "[RCTD] Building SpatialRNA object...\n")
puck <- SpatialRNA(coords, query_counts, nUMI_query)

cat(ts(), "[RCTD] Creating RCTD object...\n")
invisible(capture.output({
    myRCTD <- create.RCTD(puck, reference, max_cores=max_cores, test_mode=FALSE)
}, file='/dev/null'))

cat(ts(), "[RCTD] Running RCTD in doublet mode...\n")
invisible(capture.output({
    myRCTD <- run.RCTD(myRCTD, doublet_mode='doublet')
}, file='/dev/null'))

cat(ts(), "[RCTD] Extracting results...\n")
results_df <- myRCTD@results$results_df
weights_mat <- as.matrix(myRCTD@results$weights_doublet)
weights_df <- as.data.frame(weights_mat)
colnames(weights_df) <- c('weight_first', 'weight_second')

out <- cbind(results_df, weights_df)
out_path <- file.path(result_dir, 'rctd_result.csv')
write.csv(out, out_path)
cat(ts(), paste0("[RCTD] Results saved to ", out_path, "\n"))
cat(ts(), "[RCTD] spot_class distribution:\n")
print(table(out$spot_class))