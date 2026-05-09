suppressPackageStartupMessages({
    library(clusterProfiler)
    library(enrichplot)
    library(ggplot2)
})

options(warn = -1)
options(enrichplot.colours = c('#1e8a25', '#a1f29c'))

args <- commandArgs(trailingOnly = TRUE)
out_dir <- args[1]
name    <- args[2]
species <- if (length(args) >= 3) args[3] else "mouse"
if (species == "mouse") {
    library(org.Mm.eg.db); orgdb <- org.Mm.eg.db; kegg_org <- "mmu"
} else if (species == "human") {
    library(org.Hs.eg.db); orgdb <- org.Hs.eg.db; kegg_org <- "hsa"
} else {
    stop(paste("Unsupported species:", species))
}

setwd(out_dir)
gene_symbols <- read.csv("genelist.csv",   header = FALSE)$V1
bg_symbols   <- read.csv("background.csv", header = FALSE)$V1

gene_entrez <- bitr(gene_symbols, fromType = "SYMBOL", toType = "ENTREZID", OrgDb = orgdb)
bg_entrez   <- bitr(bg_symbols,   fromType = "SYMBOL", toType = "ENTREZID", OrgDb = orgdb)$ENTREZID
cat(paste("Converted", nrow(gene_entrez), "of", length(gene_symbols), "genes\n"))

result <- enrichKEGG(gene = gene_entrez$ENTREZID, universe = bg_entrez, organism = kegg_org,
                     pvalueCutoff = 0.05, qvalueCutoff = 0.05)
if (nrow(result) == 0) stop("No enriched KEGG pathways")
result <- setReadable(result, OrgDb = orgdb, keyType = "ENTREZID")

# Exclude 'Human Diseases' category
df <- as.data.frame(result)
if ("category" %in% colnames(df)) {
    keep <- !df$category %in% c("Human Diseases")
    result@result <- df[keep, ]
    cat(paste("Filtered:", nrow(df), "->", sum(keep), "pathways\n"))
}

p <- dotplot(result, showCategory = 10, font.size = 10) +
     scale_size_continuous(range = c(2, 6)) +
     scale_x_continuous(n.breaks = 4)
ggsave(paste0(name, ".png"), plot = p, width = 5, height = 5, dpi = 250, device = "png")

cat(paste("Saved:", file.path(getwd(), paste0(name, ".png")), "\n"))