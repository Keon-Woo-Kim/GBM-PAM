import numpy as np
import pandas as pd
import anndata
import warnings
warnings.filterwarnings("ignore", category=FutureWarning, module="anndata")
import scanpy as sc
import os, sys, subprocess, time
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
import matplotlib.patches as patches
from matplotlib.patches import Rectangle
from matplotlib.colors import LinearSegmentedColormap
import seaborn as sns
from scipy.cluster.hierarchy import linkage, leaves_list
from scipy.spatial.distance import pdist
from scipy.stats import norm, fisher_exact
import multiprocessing as mp
from datetime import datetime
from concurrent.futures import ProcessPoolExecutor, as_completed
from scipy.sparse import issparse
from sklearn.cluster import KMeans
import decoupler as dc
import re
from itertools import combinations
from statsmodels.stats.multitest import multipletests


def qc_plot(obs_before, cutoffs, scores_obs=None, scores_sim=None, threshold=None, title='', scrublet=True):

    metrics = ["n_genes_by_counts", "total_counts", "pct_counts_mt"]
    n_panels = 6 if scrublet else 4
    fig, axes = plt.subplots(1, n_panels, figsize=(3*n_panels, 3))
    rng = np.random.default_rng(0)

    # QC metric violins with min (blue) / max (red) cutoffs
    for ax, m in zip(axes[:3], metrics):
        before = obs_before[m].values
        parts = ax.violinplot([before], positions=[0], showextrema=False, widths=4)
        for body in parts["bodies"]:
            body.set_facecolor("forestgreen"); body.set_alpha(0.7)
        ax.scatter(rng.normal(0, 1, len(before)), before, s=0.05, c="black", alpha=0.1)
        lo, hi = cutoffs[m]
        if lo is not None: ax.axhline(lo, color="blue", linewidth=0.7, linestyle="--")
        if hi is not None: ax.axhline(hi, color="red",  linewidth=0.7, linestyle="--")
        ax.set_title(m, fontsize=10); ax.set_xticks([]); ax.set_xlim(-3, 3)

    # total_counts vs n_genes scatter with all four cutoffs
    ax = axes[3]
    ax.scatter(obs_before["total_counts"], obs_before["n_genes_by_counts"], s=0.5, c="gray", alpha=0.3)
    lo_c, hi_c = cutoffs["total_counts"]
    lo_g, hi_g = cutoffs["n_genes_by_counts"]
    if lo_c is not None: ax.axvline(lo_c, color="blue", linewidth=0.7, linestyle="--")
    if hi_c is not None: ax.axvline(hi_c, color="red",  linewidth=0.7, linestyle="--")
    if lo_g is not None: ax.axhline(lo_g, color="blue", linewidth=0.7, linestyle="--")
    if hi_g is not None: ax.axhline(hi_g, color="red",  linewidth=0.7, linestyle="--")
    ax.set_xlabel("total_counts", fontsize=9); ax.set_ylabel("n_genes_by_counts", fontsize=9)

    # Scrublet score histograms (if scrublet=True)
    if scrublet:
        for ax, s, name in zip(axes[4:], [scores_obs, scores_sim], ["Observed", "Simulated"]):
            ax.hist(s, bins=50, color="gray", alpha=0.7)
            if threshold is not None:
                ax.axvline(threshold, color="red", linewidth=0.7, linestyle="--")
            ax.set_title(name, fontsize=10)

    fig.suptitle(title, fontsize=11)
    plt.tight_layout()
    plt.show()
    

_WD = os.path.dirname(os.path.abspath(__file__))
INFERCNV_R_SCRIPT   = os.path.join(_WD, "InferCNV.R")
INFERCNV_GENE_ORDER = os.path.join(_WD, "data", "GRCm39_infercnv_genepos.tsv")
INFERCNV_OUT_DIR    = "result/InferCNV"

if _WD not in sys.path:
    sys.path.insert(0, _WD)
if _WD not in os.environ.get("PYTHONPATH", "").split(os.pathsep):
    os.environ["PYTHONPATH"] = _WD + os.pathsep + os.environ.get("PYTHONPATH", "")


def _infercnv_prepare_files(args):
    adata_path, group, ref_key, ref, cnv_dir = args
    ts = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    print(f"[{ts}] Preparing files for group: {group}", flush=True)

    if isinstance(ref, str): ref = [ref]
    
    adata = sc.read_h5ad(adata_path)

    X = adata.X
    data_arr = X.data if issparse(X) else X
    if not np.all(np.equal(np.mod(data_arr, 1), 0)):
        raise ValueError(f"[{group}] adata.X must contain raw integer counts.")

    group_dir = os.path.join(cnv_dir, f"InferCNV_{group}")
    os.makedirs(group_dir, exist_ok=True)

    adata.obs["infercnv_celltype"] = adata.obs[ref_key].apply(
        lambda x: "ref" if x in ref else "unknown").astype("category")

    adata.to_df().T.to_csv(os.path.join(group_dir, f"{group}.tsv"), sep="\t", index=True)
    adata.obs[["infercnv_celltype"]].to_csv(
        os.path.join(group_dir, f"{group}_annotation.tsv"), sep="\t", index=True, header=False)

    ts = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    return f"[{ts}] {group} files prepared."


def _infercnv_run_single(args):
    group, cnv_dir, threads_per_group, overwrite = args
    group_dir = os.path.join(cnv_dir, f"InferCNV_{group}")
    final_file = os.path.join(group_dir, f"{group}_output.csv")

    if not overwrite and os.path.exists(final_file):
        ts = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        return (group, True, f"[{ts}] ✅ {group} already done. Skipping.")

    cmd = ["Rscript", INFERCNV_R_SCRIPT, cnv_dir, group, INFERCNV_GENE_ORDER]
    ts = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    print(f"[{ts}] Starting InferCNV for {group} ({threads_per_group} threads)", flush=True)

    env = os.environ.copy()
    for k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "OPENMP_NUM_THREADS"):
        env[k] = str(threads_per_group)

    start = time.time()
    try:
        proc = subprocess.run(cmd, capture_output=True, text=True, env=env)
        if proc.returncode != 0:
            ts = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
            return (group, False, f"[{ts}] ❌ Error in {group}: {proc.stderr[-500:]}")
        if os.path.exists(final_file):
            elapsed = (time.time() - start) / 60
            ts = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
            return (group, True, f"[{ts}] ✅ {group} done in {elapsed:.1f} min.")
        ts = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        return (group, False, f"[{ts}] ⚠️ No output file for {group}.")
    except Exception as e:
        ts = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        return (group, False, f"[{ts}] ❌ Exception in {group}: {e}")


def run_infercnv(adata, ref_key, ref, groupby, groups=None, n_cpu=24, overwrite=False):
    if ref_key not in adata.obs.columns:
        raise ValueError(f"ref_key '{ref_key}' not in adata.obs.columns")
    if groupby not in adata.obs.columns:
        raise ValueError(f"groupby '{groupby}' not in adata.obs.columns")

    X = adata.X
    data_arr = X.data if issparse(X) else X
    if not np.all(np.equal(np.mod(data_arr, 1), 0)):
        raise ValueError("adata.X must contain raw integer counts.")
            
    cnv_dir = os.path.abspath(INFERCNV_OUT_DIR)
    os.makedirs(cnv_dir, exist_ok=True)

    if overwrite:
        ts = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        print(f"[{ts}] Cleaning {cnv_dir} for overwrite...")
        for item in os.listdir(cnv_dir):
            p = os.path.join(cnv_dir, item)
            if os.path.isdir(p) and item.startswith("InferCNV_"):
                subprocess.run(["rm", "-rf", p])

    all_groups = adata.obs[groupby].unique()
    if groups is None:
        groups_to_process = list(all_groups)
    else:
        if isinstance(groups, str): groups = [groups]
        groups_to_process = [g for g in groups if g in all_groups]

    ts = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    print(f"[{ts}] Running InferCNV for {len(groups_to_process)} groups: {', '.join(map(str, groups_to_process))}")

    # --- Prep phase ---
    groups_to_generate = []
    for g in groups_to_process:
        check = [os.path.join(cnv_dir, f"InferCNV_{g}", f"{g}.tsv"),
                 os.path.join(cnv_dir, f"InferCNV_{g}", f"{g}_annotation.tsv")]
        if overwrite or not all(os.path.exists(f) for f in check):
            groups_to_generate.append(g)

    if groups_to_generate:
        tmp_paths = []
        for g in groups_to_generate:
            tmp_path = os.path.join(cnv_dir, f"_tmp_adata_{g}.h5ad")
            adata[adata.obs[groupby] == g].copy().write_h5ad(tmp_path)
            tmp_paths.append(tmp_path)
        prep_args = [(tmp_paths[i], g, ref_key, ref, cnv_dir) for i, g in enumerate(groups_to_generate)]
        try:
            with ProcessPoolExecutor(max_workers=n_cpu, mp_context=mp.get_context("forkserver")) as ex:
                for fut in as_completed([ex.submit(_infercnv_prepare_files, a) for a in prep_args]):
                    print(fut.result(), flush=True)
        finally:
            for p in tmp_paths:
                if os.path.exists(p):
                    os.remove(p)

    # --- Run phase ---
    threads_per_group = max(1, n_cpu // min(len(groups_to_process), n_cpu))
    ts = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    print(f"\n[{ts}] Running with {threads_per_group} threads per group...")

    run_args = [(g, cnv_dir, threads_per_group, overwrite) for g in groups_to_process]
    results = []
    with ProcessPoolExecutor(max_workers=n_cpu, mp_context=mp.get_context("forkserver")) as ex:
        for fut in as_completed([ex.submit(_infercnv_run_single, a) for a in run_args]):
            r = fut.result()
            results.append(r)
            print(r[2], flush=True)

    failed = [g for g, ok, _ in results if not ok]
    if failed:
        raise RuntimeError(f"InferCNV failed for: {', '.join(map(str, failed))}")

    ts = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    print(f"\n[{ts}] *** InferCNV completed for all groups! ***\n")
    
    
def _load_infercnv_matrix(args):
    sample, result_dir = args
    output_file = os.path.join(result_dir, f"InferCNV_{sample}", f"{sample}_output.csv")
    if not os.path.exists(output_file):
        ts = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        print(f"[{ts}] ✗ {sample}: output file not found", flush=True)
        return sample, None
    df = pd.read_csv(output_file, index_col=0)
    ts = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    print(f"[{ts}] ✓ {sample}: {df.shape[0]} cells, {df.shape[1]} genes", flush=True)
    return sample, df


def process_infercnv(adata, n_cpu=24, threshold=0.01):
    cnv_dir = os.path.abspath(INFERCNV_OUT_DIR)
    samples = [d.replace("InferCNV_", "") for d in os.listdir(cnv_dir)
               if os.path.isdir(os.path.join(cnv_dir, d)) and d.startswith("InferCNV_")]

    ts = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    print(f"[{ts}] Loading {len(samples)} samples...")

    raw = {}
    args_list = [(s, cnv_dir) for s in samples]
    with ProcessPoolExecutor(max_workers=n_cpu, mp_context=mp.get_context("forkserver")) as ex:
        for fut in as_completed([ex.submit(_load_infercnv_matrix, a) for a in args_list]):
            sample, df = fut.result()
            if df is not None:
                raw[sample] = df

    # --- Compute rescaling factor from merged values ---
    all_values = np.concatenate([df.values.flatten() for df in raw.values()])
    all_values = all_values[~np.isnan(all_values)]
    significant = all_values[np.abs(all_values - 1.0) >= threshold]

    ts = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    print(f"[{ts}] Significant values: {len(significant)}/{len(all_values)} ({100*len(significant)/len(all_values):.1f}%)")

    if len(significant) < 2:
        raise ValueError(f"Only {len(significant)} significant values (|x - 1| >= {threshold}). "
                         f"Lower `threshold` or check InferCNV output.")

    rng = np.random.default_rng(0)
    if len(significant) > 1_000_000:
        significant = significant[rng.choice(len(significant), 1_000_000, replace=False)]

    kmeans = KMeans(n_clusters=2, random_state=42, n_init=10).fit(significant.reshape(-1, 1))
    centroids = kmeans.cluster_centers_.flatten()
    one_copy_shift = np.mean(np.abs(centroids - 1.0))
    rescaling_factor = 0.5 / one_copy_shift

    ts = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    print(f"[{ts}] Centroids: {centroids[0]:.3f}, {centroids[1]:.3f} | rescaling factor: {rescaling_factor:.4f}")

    # --- Apply scaling per sample ---
    scaled = {s: 1 + (df - 1) * rescaling_factor for s, df in raw.items()}

    # --- Histogram ---
    all_scaled = np.concatenate([df.values.flatten() for df in scaled.values()])
    all_scaled = all_scaled[~np.isnan(all_scaled)]
    if len(all_scaled) > 5_000_000:
        all_scaled = all_scaled[rng.choice(len(all_scaled), 5_000_000, replace=False)]

    hist, bin_edges = np.histogram(all_scaled, bins=200)
    freq = hist * 100 / len(all_scaled)
    valid = np.where(freq >= 0.1)[0]
    if len(valid) > 0:
        xlim_min = bin_edges[max(0, valid.min() - 1)]
        xlim_max = bin_edges[min(len(bin_edges) - 1, valid.max() + 2)]
    else:
        xlim_min, xlim_max = all_scaled.min(), all_scaled.max()

    plt.figure(figsize=(8, 5))
    weights = np.ones_like(all_scaled) * 100 / len(all_scaled)
    plt.hist(all_scaled, bins=200, weights=weights, alpha=0.7, color="steelblue", edgecolor="black")
    plt.axvline(0.5, color="blue",  linestyle="--", label="1-copy loss (0.5)")
    plt.axvline(1.0, color="green", linestyle="-",  label="Neutral (1.0)")
    plt.axvline(1.5, color="red",   linestyle="--", label="1-copy gain (1.5)")
    plt.yscale("log"); plt.ylim(0.1, 100); plt.xlim(xlim_min, xlim_max)
    plt.xlabel("Scaled CNV value"); plt.ylabel("Percentage (%)")
    plt.title("Distribution of scaled InferCNV values")
    plt.legend(); plt.grid(axis="y", alpha=0.5, linestyle="--"); plt.tight_layout(); plt.show()

    # --- Write infercnv_score from scaled matrices ---
    obs_idx = adata.obs.index
    all_scores = {}
    for sample, mat in scaled.items():
        scores = pd.Series(np.mean(np.abs(mat.values - 1.0), axis=1), index=mat.index)
        common = scores.index.intersection(obs_idx)
        all_scores.update(scores.loc[common].to_dict())

    adata.obs["infercnv_score"] = np.nan
    adata.obs.loc[list(all_scores.keys()), "infercnv_score"] = list(all_scores.values())

    ts = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    print(f"[{ts}] Done. Wrote infercnv_score to {len(all_scores)} cells.")

    return raw


def heatmap_infercnv(cnv_dict, adata, groupby=None, group_order=None, subset_key=None, subset=None, max_cells=None):
    
    # ---- Merge all samples ----
    valid_cells = set(adata.obs.index)
    frames = []
    for s, df in cnv_dict.items():
        overlap = df.index.intersection(valid_cells)
        if len(overlap) > 0:
            frames.append(df.loc[overlap])
    if not frames:
        raise ValueError("No cells from adata found in cnv_dict.")

    common_genes = set(frames[0].columns)
    for df in frames[1:]:
        common_genes &= set(df.columns)
    common_genes = sorted(common_genes, key=lambda g: frames[0].columns.get_loc(g))
    frames = [df[common_genes] for df in frames]
    cnv_data = pd.concat(frames, axis=0)
    cnv_data = cnv_data[~cnv_data.index.duplicated(keep="first")]

    if subset_key is not None and subset is not None:
        if isinstance(subset, str):
            subset = [subset]
        keep = adata.obs[adata.obs[subset_key].isin(subset)].index
        cnv_data = cnv_data.loc[cnv_data.index.intersection(keep)]
        if cnv_data.empty:
            raise ValueError("No cells remaining after subset filtering.")

    total_cells = len(cnv_data)
    downsampled = False

    # ---- Downsample (proportional by group if groupby) ----
    if max_cells is not None and total_cells > max_cells:
        downsampled = True
        if groupby is not None and groupby in adata.obs.columns:
            cell_groups = adata.obs.loc[cnv_data.index, groupby]
            counts = cell_groups.value_counts()
            total = counts.sum()
            sampled = []
            for grp, cnt in counts.items():
                cells = cell_groups[cell_groups == grp].index.tolist()
                n = max(1, int(round(max_cells * cnt / total)))
                sampled.extend(cells if len(cells) <= n else
                               np.random.choice(cells, n, replace=False).tolist())
            cnv_data = cnv_data.loc[sampled]
            if len(cnv_data) > max_cells:
                cnv_data = cnv_data.sample(n=max_cells, random_state=42)
        else:
            cnv_data = cnv_data.sample(n=max_cells, random_state=42)

    cell_metadata = adata.obs.loc[cnv_data.index].copy()
    group_boundaries = []

    # ---- Cell ordering: group + within-group clustering ----
    if groupby is not None:
        if groupby not in adata.obs.columns:
            raise ValueError(f"groupby '{groupby}' not in adata.obs.columns")
        if group_order is not None:
            groups = [g for g in group_order if g in cell_metadata[groupby].values]
        elif hasattr(cell_metadata[groupby], "cat"):
            groups = [g for g in cell_metadata[groupby].cat.categories
                      if g in cell_metadata[groupby].values]
        else:
            groups = sorted(cell_metadata[groupby].dropna().unique())

        ordered = []
        for grp in groups:
            cells = cell_metadata[cell_metadata[groupby] == grp].index.tolist()
            cells = [c for c in cells if c in cnv_data.index]
            if len(cells) > 1:
                try:
                    dist = np.nan_to_num(pdist(cnv_data.loc[cells].values, metric="correlation"), nan=0.0)
                    leaves = leaves_list(linkage(dist, method="ward"))
                    cells = [cells[i] for i in leaves]
                except Exception as e:
                    print(f"Warning: clustering failed for {grp}: {e}")
            start = len(ordered); ordered.extend(cells); end = len(ordered)
            group_boundaries.append((start, end, grp))
        cnv_data = cnv_data.loc[ordered]
        cell_metadata = adata.obs.loc[cnv_data.index].copy()

    # ---- Sidebar row_colors ----
    row_colors = None
    if groupby is not None:
        ck = f"{groupby}_colors"
        if hasattr(cell_metadata[groupby], "cat"):
            uniq = cell_metadata[groupby].cat.categories.tolist()
        else:
            uniq = sorted(cell_metadata[groupby].dropna().unique())
        if ck in adata.uns and len(adata.uns[ck]) >= len(uniq):
            mapping = {u: adata.uns[ck][i] for i, u in enumerate(uniq)}
        else:
            fb = sns.color_palette("tab20", len(uniq))
            mapping = {u: mcolors.rgb2hex(fb[i]) for i, u in enumerate(uniq)}
        row_colors = cell_metadata[groupby].map(mapping)

    # ---- Heatmap ----
    custom_bwr = ("#0d165b", "#18267c", "#243da9", "#3c5ec8", "#8eaee7","#ffffff",
                  "#e78e8e", "#c84d4d", "#a92d2d", "#7c1a1a", "#5b100d")

    cmap = mcolors.LinearSegmentedColormap.from_list("custom", [mcolors.hex2color(p) for p in custom_bwr], N=256)

    g = sns.clustermap(cnv_data, cmap=cmap, col_cluster=False, row_cluster=False,
                       row_colors=row_colors, vmin=0.5, vmax=1.5, figsize=(12, 8),
                       dendrogram_ratio=(0.001, 0.001),
                       cbar_pos=(0.85, 0.15, 0.08, 0.04),
                       cbar_kws={"orientation": "horizontal"})

    g.ax_heatmap.set_yticks([]); g.ax_heatmap.set_yticklabels([])
    for spine in g.ax_heatmap.spines.values():
        spine.set_visible(True); spine.set_linewidth(1)
    if row_colors is not None:
        g.ax_row_colors.set_xticklabels(g.ax_row_colors.get_xticklabels(), fontsize=12)
    g.cax.tick_params(labelsize=12)
    for ax in (g.ax_row_dendrogram, g.ax_col_dendrogram):
        ax.set_visible(False)

    # ---- Chromosome boundaries ----
    if os.path.exists(INFERCNV_GENE_ORDER):
        gp = pd.read_csv(INFERCNV_GENE_ORDER, sep="\t", header=None, names=["gene", "chr", "start", "end"])
        g2c = dict(zip(gp["gene"], gp["chr"]))
        gene_chrs = [g2c.get(x) for x in cnv_data.columns]
        prev, chr_start = None, 0
        chr_mids, chr_names = [], []
        for i, ch in enumerate(gene_chrs):
            if ch != prev and ch is not None:
                if prev is not None:
                    g.ax_heatmap.axvline(i, color="black", linewidth=0.5, alpha=0.6)
                    chr_mids.append((chr_start + i) / 2)
                    chr_names.append(prev.replace("chr", ""))
                chr_start, prev = i, ch
        if prev is not None:
            chr_mids.append((chr_start + len(gene_chrs)) / 2)
            chr_names.append(prev.replace("chr", ""))
        if chr_mids:
            g.ax_heatmap.set_xticks(chr_mids)
            g.ax_heatmap.set_xticklabels(chr_names, fontsize=12, rotation=0)
            g.ax_heatmap.tick_params(axis="x", length=0, pad=5)

    # ---- Group separators ----
    for start, _, _ in group_boundaries:
        if start > 0:
            g.ax_heatmap.axhline(start, color="black", linewidth=0.5, alpha=0.8)
            if row_colors is not None:
                g.ax_row_colors.axhline(start, color="black", linewidth=0.5, alpha=0.8)

    # ---- Title ----
    n_cells = cnv_data.shape[0]
    title = f"INFERCNV heatmap - {n_cells} cells" + (" (downsampled)" if downsampled else "")
    g.fig.suptitle(title, fontsize=12, y=1.01)

    return g


def plot_mp_heatmap(nmf_refined, MP_dict, sample_dict, adata=None, figsize=(8, 8), vmin=0, vmax=50):

    # Flatten programs by MP order
    ordered_programs = [p for MP_name in MP_dict for p in MP_dict[MP_name]["source_programs"]]

    # Build pairwise overlap matrix
    sub = {p: nmf_refined[p] for p in ordered_programs}
    overlap_df = pd.DataFrame(index=sub.keys(), columns=sub.keys(), dtype=int).fillna(0)
    for p1, v1 in sub.items():
        for p2, v2 in sub.items():
            overlap_df.at[p1, p2] = len(set(v1["genes"]).intersection(v2["genes"]))

    # Sample IDs from program names
    sample_ids = [p.split('-')[0] for p in ordered_programs]

    # Build annotations: mouse (top) + stage (bottom)
    annotations = []

    # Mouse colors
    if adata is not None and 'mouse_colors' in adata.uns:
        mouse_colors = adata.uns['mouse_colors']
    else:
        unique_samples = sorted(set(sample_ids))
        palette = sns.color_palette("Set1", len(unique_samples)) if len(unique_samples) < 10 else sns.color_palette("tab20", len(unique_samples))
        mouse_colors = {s: palette[i] for i, s in enumerate(unique_samples)}
    annotations.append({'key': 'mouse', 'values': sample_ids, 'colors': mouse_colors})

    # Stage values via sample_dict
    stage_values = []
    for s in sample_ids:
        val = sample_dict.get(s, 'Unknown')
        if isinstance(val, (list, tuple)):
            val = val[0]
        stage_values.append(str(val))

    # Stage colors
    if adata is not None and 'stage_colors' in adata.uns:
        raw = adata.uns['stage_colors']
        if isinstance(raw, (list, np.ndarray)):
            unique_stages = sorted(set(stage_values))
            stage_colors = {c: raw[i] for i, c in enumerate(unique_stages)}
        else:
            stage_colors = raw
    else:
        unique_stages = sorted(set(stage_values))
        palette = sns.color_palette("Set1", len(unique_stages)) if len(unique_stages) < 10 else sns.color_palette("tab20", len(unique_stages))
        stage_colors = {c: palette[i] for i, c in enumerate(unique_stages)}
    annotations.append({'key': 'stage', 'values': stage_values, 'colors': stage_colors})

    # Layout
    fig = plt.figure(figsize=figsize)
    left_margin   = 0.1
    right_margin  = 0.85
    top_margin    = 0.95
    bottom_margin = 0.1
    cbar_width    = 0.025
    label_width   = 0.07
    annot_height  = 0.03
    gap           = 0.005

    reserved_annot_rows = 2
    heatmap_top    = top_margin - reserved_annot_rows * (annot_height + gap)
    heatmap_height = heatmap_top - bottom_margin
    cbar_height    = heatmap_height * 0.25
    cbar_bottom    = bottom_margin + 0.03

    # Annotation axes (mouse on top, stage below)
    annot_axes = []
    for i in range(reserved_annot_rows):
        pos_from_top = top_margin - (i * (annot_height + gap))
        label_ax = plt.axes([left_margin - label_width, pos_from_top - annot_height, label_width - 0.01, annot_height])
        label_ax.text(1.0, 0.5, annotations[i]['key'], ha='right', va='center', fontsize=10)
        label_ax.axis('off')
        annot_ax = plt.axes([left_margin, pos_from_top - annot_height, right_margin - left_margin, annot_height])
        annot_axes.append(annot_ax)

    # Heatmap and colorbar (cbar inside)
    ax_heatmap = fig.add_axes([left_margin, bottom_margin, right_margin - left_margin, heatmap_height])
    cbar_ax = fig.add_axes([left_margin + 0.03, bottom_margin + 0.03, cbar_width, cbar_height])
    cbar_ax.patch.set_alpha(0)

    # Plot annotation bars
    for ann, ax in zip(annotations, annot_axes):
        annot_colors = []
        for val in ann['values']:
            c = ann['colors'].get(val, (0.8, 0.8, 0.8))
            if isinstance(c, str):
                c = mcolors.to_rgb(c)
            annot_colors.append(c)
        ax.imshow(np.array([annot_colors]), aspect='auto')
        ax.set_xticks([])
        ax.set_yticks([])
        for spine in ax.spines.values():
            spine.set_visible(True)
            spine.set_linewidth(0.5)
            spine.set_edgecolor('black')

    # Heatmap
    custom_reds = ["#e9e9e3", "#c74423", "#9e1010", "#780707", "#290000"]
    cmap = LinearSegmentedColormap.from_list("custom_reds", custom_reds)
    sns.heatmap(overlap_df, cmap=cmap, vmin=vmin, vmax=vmax, cbar=True, square=False, ax=ax_heatmap, cbar_ax=cbar_ax)
    ax_heatmap.tick_params(left=False, bottom=False, labelleft=False, labelbottom=False)
    cbar_ax.tick_params(labelsize=8)
    cbar_ax.set_title('Gene\noverlap', fontsize=8, pad=10)

    for spine in ax_heatmap.spines.values():
        spine.set_visible(True)
        spine.set_linewidth(0.5)
        spine.set_edgecolor('black')

    # MP cluster rectangles
    current_pos = 0
    for MP_name, MP_data in MP_dict.items():
        n = len(MP_data["source_programs"])
        rect = patches.Rectangle((current_pos, current_pos), n, n, linewidth=2, edgecolor='k', facecolor='none')
        ax_heatmap.add_patch(rect)
        current_pos += n

    return fig, ax_heatmap


def stacked_area_plot(adata, col_key, row_key, rows, cols):
    
    # --- Filter obs to selected rows/cols and count cells per (row, col) ---
    df = adata.obs[[row_key, col_key]]
    df = df[df[row_key].isin(rows) & df[col_key].isin(cols)]
    counts = df.groupby([row_key, col_key], observed=True).size().unstack(fill_value=0)

    # --- Reorder to match user-specified order, then convert to row-wise proportions (%) ---
    pct = counts.reindex(index=rows, columns=cols, fill_value=0).div(counts.sum(axis=1), axis=0) * 100

    # --- Resolve colors: adata.uns['{col_key}_colors'] if present, else tab20 ---
    ckey = f'{col_key}_colors'
    if ckey in adata.uns:
        cats = adata.obs[col_key].astype('category').cat.categories.tolist()
        cmap = {c: adata.uns[ckey][i % len(adata.uns[ckey])] for i, c in enumerate(cats)}
    else:
        cmap = {c: plt.get_cmap('tab20')(i % 20) for i, c in enumerate(cols)}
    colors = [cmap[c] for c in cols]

    # --- Draw stacked area; add vertical dividers between rows and a bounding box ---
    fig, ax = plt.subplots(figsize=(8, 4))
    x = np.arange(len(rows))
    ax.stackplot(x, [pct[c].values for c in cols], labels=cols, colors=colors)
    for xi in x[1:-1]:
        ax.plot([xi, xi], [0, 100], linestyle='--', color='k', linewidth=0.5)
    ax.add_patch(Rectangle((x[0], 0), x[-1]-x[0], 100, fill=False, edgecolor='k', linewidth=1.5))

    # --- Axis limits, ticks, and labels ---
    ax.set_ylim([0, 103]); ax.margins(x=0.05)
    ax.set_xticks(x); ax.set_xticklabels(rows, fontsize=13, ha='center')
    ax.tick_params(axis='x', length=10, pad=5)
    ax.tick_params(axis='y', length=10, pad=5, labelsize=13)
    ax.set_ylabel('Proportion (%)', fontsize=13, labelpad=15)

    # --- Grid, spines, legend ---
    ax.grid(axis='y', color='gray', alpha=0.5, linestyle='--'); ax.set_axisbelow(True)
    ax.spines['right'].set_visible(False); ax.spines['top'].set_visible(False)
    ax.legend(cols, fontsize=12, ncol=1, frameon=True, title=r"$\bf{%s}$" % col_key,
              title_fontsize=12, bbox_to_anchor=[0.6, 0.9, 0.8, 0])

    fig.tight_layout()
    return fig, ax


def spider_plot(adata, groupby, groups, pathway_db):
    
    # Build domain → list of GO IDs from pathway_db, preserving first-appearance order
    domains = list(dict.fromkeys(pathway_db['Domain'].tolist()))
    domain_to_ids = {d: pathway_db.loc[pathway_db['Domain'] == d, 'ID'].tolist() for d in domains}

    # Build pathway lookup: GO ID → (Name, gene list)
    db = pathway_db.set_index('ID')
    lookup = {}
    for gid in db.index:
        row = db.loc[gid]
        genes = [g.strip() for g in str(row['Genes']).split(';') if g.strip()]
        lookup[gid] = (row['Name'], genes)

    # Build network DataFrame (source=pathway, target=gene) for AUCell
    net_rows = []
    for gid, (name, genes) in lookup.items():
        src = f"{gid}_{name}"
        net_rows.extend({'source': src, 'target': g} for g in genes)
    net = pd.DataFrame(net_rows)

    # Subset to selected groups and compute AUCell scores per cell
    sub = adata[adata.obs[groupby].isin(groups), :].copy()
    dc.mt.aucell(data=sub, net=net, tmin=5, verbose=True)
    sources = net['source'].unique().tolist()
    auc = pd.DataFrame(sub.obsm['score_aucell'], index=sub.obs.index, columns=sources)
    auc['_grp'] = sub.obs[groupby].values

    # Mean AUCell per (group, pathway), then z-score each pathway across groups
    mean_scores = auc.groupby('_grp', observed=True)[sources].mean().reindex(groups)
    z_scores = mean_scores.sub(mean_scores.mean(axis=0), axis=1).div(
        mean_scores.std(axis=0, ddof=1).replace(0, np.nan), axis=1).fillna(0.0)

    # Aggregate z-scored pathways into domain scores (mean within each domain)
    src_to_id = {f"{gid}_{name}": gid for gid, (name, _) in lookup.items()}
    domain_scores = pd.DataFrame(index=groups, columns=domains, dtype=float)
    for domain, ids in domain_to_ids.items():
        valid = [s for s in sources if src_to_id[s] in ids]
        domain_scores[domain] = z_scores[valid].mean(axis=1) if valid else 0.0

    # Build detailed long-format table for export
    rows_out = []
    for grp in groups:
        for domain, ids in domain_to_ids.items():
            for gid in ids:
                name = lookup[gid][0]; src = f"{gid}_{name}"
                rows_out.append({'Domain': domain, 'Pathway_ID': gid, 'Pathway_Name': name,
                                 'Group': grp, 'Score': mean_scores.loc[grp, src],
                                 'Z-Score': z_scores.loc[grp, src]})
    detailed_df = pd.DataFrame(rows_out)

    # Resolve colors: adata.uns['{groupby}_colors'] if present, else tab20
    ckey = f'{groupby}_colors'
    if ckey in adata.uns:
        cats = adata.obs[groupby].astype('category').cat.categories.tolist()
        cmap = {c: adata.uns[ckey][i % len(adata.uns[ckey])] for i, c in enumerate(cats)}
    else:
        cmap = {g: plt.get_cmap('tab20')(i % 20) for i, g in enumerate(groups)}
    colors = [cmap[g] for g in groups]

    # Compute angles for each domain axis (closed loop for plotting)
    n = len(domains)
    angles = [k / float(n) * 2 * np.pi for k in range(n)]; angles += angles[:1]

    # Draw spider plot: line, fill, and dots for each group
    fig, ax = plt.subplots(figsize=(8, 8), subplot_kw=dict(projection='polar'))
    for i, grp in enumerate(groups):
        vals = list(domain_scores.loc[grp, domains].values); vals += vals[:1]
        ax.plot(angles, vals, 'o-', linewidth=2, label=grp, color=colors[i])
        ax.fill(angles, vals, alpha=0.2, color=colors[i])
        ax.scatter(angles[:-1], vals[:-1], s=100, color=colors[i], zorder=10)

    # Axis orientation, tick labels, and grid styling
    ax.set_theta_offset(np.pi / 2); ax.set_theta_direction(-1)
    ax.set_xticks(angles[:-1]); ax.set_xticklabels([])
    tl = [-2, -1, 0, 1, 2]
    ax.set_ylim(min(tl), max(tl)); ax.set_yticks(tl)
    ax.set_yticklabels([str(v) for v in tl], fontsize=11, color='gray')
    ax.set_rlabel_position(2)
    for lab in ax.yaxis.get_ticklabels():
        lab.set_horizontalalignment('right'); lab.set_verticalalignment('top')
    ax.grid(color='gray', linewidth=0.5, linestyle='-', alpha=0.3)

    # Manually place domain labels at the tip of each axis (avoids clipping)
    for angle, domain in zip(angles[:-1], domains):
        ax.text(angle, max(tl) * 1.1, domain, ha='center', va='center', size=16, zorder=1000)

    # Legend outside plot area
    ax.legend(loc='upper left', bbox_to_anchor=(1.15, 1.0), fontsize=15, frameon=True,
              labelspacing=0.6, handletextpad=0.8, borderpad=0.65, handlelength=2.0)
    fig.tight_layout()
    return fig, detailed_df


def _null_worker(args):
    idx_list, X_sub, var_index, gene_dict, iter_num = args
    X_shuf = X_sub.copy()
    for j in range(X_shuf.shape[1]):
        np.random.shuffle(X_shuf[:, j])
    adata_shuf = anndata.AnnData(X=X_shuf)
    adata_shuf.obs_names = idx_list
    adata_shuf.var_names = var_index
    results = {}
    for prog, gene_list in gene_dict.items():
        valid_genes = [g for g in gene_list if g in adata_shuf.var_names]
        sc.tl.score_genes(adata_shuf, gene_list=valid_genes, ctrl_size=len(valid_genes),
                          n_bins=25, score_name=f'Score_{prog}')
        results[prog] = adata_shuf.obs[f'Score_{prog}'].values.tolist()
    return results


def hybrid_analysis(adata, NMF_df, obs_key, obs_key_cycling=None, obs_key_hybrid='celltype_hybrid',
                    n_iter=20, n_sample=5000, n_workers=10, gap_percentile=95, fisher_p=0.05):

    # Filter out cycling programs from NMF_df
    target_cols = [c for c in NMF_df.columns if not c.startswith('Cycling')]
    NMF_df_target = NMF_df[target_cols]
    programs = list(NMF_df_target.columns)

    # Mask non-cycling cells (analysis is restricted to these)
    if obs_key_cycling is None:
        nc_mask = pd.Series(True, index=adata.obs_names)
    else:
        nc_mask = adata.obs[obs_key_cycling] != 'Cycling cell'
    adata_nc = adata[nc_mask].copy()
    print(f"Non-cycling cells: {adata_nc.n_obs} / {adata.n_obs}")

    # Auto-detect collapse groups: e.g., MES1, MES2 -> MES-like
    collapse_groups = {}
    for col in programs:
        if '-like' in col:
            annot = re.sub(r'\d+', '', col).replace('-like', '') + '-like'
            collapse_groups.setdefault(annot, []).append(col)
        else:
            collapse_groups.setdefault(col, []).append(col)
    annots = list(collapse_groups.keys())
    print(f"Annotations for hybrid detection: {annots}\n")

    # Score non-cycling cells with raw (unnormalized) NMF signatures
    print(f"[{datetime.now().strftime('%Y-%m-%d %H:%M:%S')}] Scoring non-cycling cells (raw)...")
    for prog in programs:
        genes = NMF_df_target[prog].dropna().tolist()
        sc.tl.score_genes(adata_nc, gene_list=genes, ctrl_size=len(genes), n_bins=25,
                          score_name=f'Score_raw_{prog}')

    # Collapse subprogram scores into annotation-level scores (max)
    for annot, progs in collapse_groups.items():
        adata_nc.obs[f'Score_raw_{annot}'] = adata_nc.obs[[f'Score_raw_{p}' for p in progs]].max(axis=1)

    # Build null distribution via shuffled expression (parallel)
    gene_dict = {col: NMF_df_target[col].dropna().tolist() for col in programs}
    var_index = list(adata_nc.var_names)
    obs_name_to_pos = {name: i for i, name in enumerate(adata_nc.obs_names)}
    X_full = adata_nc.X.toarray() if hasattr(adata_nc.X, 'toarray') else adata_nc.X.copy()

    args_list = []
    for i in range(n_iter):
        idx = np.random.choice(adata_nc.obs_names, size=min(n_sample, adata_nc.n_obs), replace=False)
        pos = [obs_name_to_pos[x] for x in idx]
        args_list.append((list(idx), X_full[pos], var_index, gene_dict, i + 1))

    print(f"[{datetime.now().strftime('%Y-%m-%d %H:%M:%S')}] Null distribution started ({n_iter} iterations, {n_workers} workers)")
    null_scores = {p: [] for p in programs}
    with ProcessPoolExecutor(max_workers=n_workers) as executor:
        for result in executor.map(_null_worker, args_list):
            for p in programs:
                null_scores[p].extend(result[p])
    null_scores = {p: np.array(v) for p, v in null_scores.items()}

    # Collapse null scores at annotation level (parallel to real-score collapse)
    null_scores_collapsed = {}
    for annot, progs in collapse_groups.items():
        null_scores_collapsed[annot] = np.max(np.stack([null_scores[p] for p in progs]), axis=0)
    print(f"[{datetime.now().strftime('%Y-%m-%d %H:%M:%S')}] Done. {len(null_scores_collapsed[annots[0]])} null scores per annotation")

    # Z-test against null distribution + BH correction per cell
    null_mean_c = {s: null_scores_collapsed[s].mean() for s in annots}
    null_std_c = {s: null_scores_collapsed[s].std(ddof=1) for s in annots}
    raw_score_df = adata_nc.obs[[f'Score_raw_{s}' for s in annots]].values
    pvals = np.zeros((adata_nc.n_obs, len(annots)))
    for j, s in enumerate(annots):
        z = (raw_score_df[:, j] - null_mean_c[s]) / null_std_c[s]
        pvals[:, j] = norm.sf(z)
    padj = np.zeros_like(pvals)
    for i in range(pvals.shape[0]):
        _, adj, _, _ = multipletests(pvals[i], method='fdr_bh')
        padj[i] = adj
    padj_df = pd.DataFrame(padj, index=adata_nc.obs_names, columns=annots)

    n_sig = (padj_df < 0.05).sum(axis=1)
    print(f"2+ significant: {(n_sig >= 2).sum()} / {adata.n_obs} ({(n_sig >= 2).sum()/adata.n_obs*100:.1f}%)")

    # Determine gap threshold from null distribution (top1 - top2 score gap)
    null_matrix = np.stack([null_scores_collapsed[s] for s in annots], axis=1)
    sorted_null = np.sort(null_matrix, axis=1)[:, ::-1]
    gap_threshold = np.percentile(sorted_null[:, 0] - sorted_null[:, 1], gap_percentile)
    print(f"Gap threshold ({gap_percentile}th percentile): {gap_threshold:.4f}")

    # Hybrid candidates: cells with 2+ significant annotations and small top1-top2 gap
    real_scores_nc = adata_nc.obs[[f'Score_raw_{s}' for s in annots]]
    hybrid_mask = pd.Series(False, index=adata_nc.obs_names)
    hybrid_pairs = pd.Series('', index=adata_nc.obs_names)
    candidates = padj_df.index[(padj_df < 0.05).sum(axis=1) >= 2]
    for cell in candidates:
        sig_annots = padj_df.columns[padj_df.loc[cell] < 0.05].tolist()
        cell_scores = real_scores_nc.loc[cell, [f'Score_raw_{s}' for s in sig_annots]].sort_values(ascending=False)
        if cell_scores.iloc[0] - cell_scores.iloc[1] < gap_threshold:
            top2 = sorted([cell_scores.index[0].replace('Score_raw_', '').replace('-like', ''),
                           cell_scores.index[1].replace('Score_raw_', '').replace('-like', '')])
            hybrid_mask[cell] = True
            hybrid_pairs[cell] = f"{top2[0]}-{top2[1]}"
    print(f"Hybrid candidates: {len(candidates)}  Hybrid cells: {hybrid_mask.sum()} ({hybrid_mask.sum()/len(padj_df)*100:.1f}%)")

    # Compute observed pair frequencies and per-annotation frequencies (for O/E)
    resolved_mask = adata_nc.obs[obs_key] != 'Unresolved'
    denom = resolved_mask.sum()
    n_total_nc = adata_nc.n_obs
    annot_freq = {s: (adata_nc.obs.loc[resolved_mask, obs_key] == s).sum() / denom for s in annots}
    print(f"  Annotation frequencies: { {s: f'{v:.4f}' for s, v in annot_freq.items()} }")
    obs_pairs = hybrid_pairs[hybrid_mask].value_counts().to_dict()
    annots_stripped = [a.replace('-like', '') for a in annots]
    all_pairs = [f"{a}-{b}" for a, b in combinations(sorted(annots_stripped), 2)]
    annot_freq_stripped = {s.replace('-like', ''): v for s, v in annot_freq.items()}

    # Raw O/E ratio (log2 observed/expected for each pair)
    oe_ratio = {}
    for a, b in combinations(sorted(annots_stripped), 2):
        pair = f"{a}-{b}"
        obs_f = obs_pairs.get(pair, 0) / n_total_nc
        exp_f = annot_freq_stripped[a] * annot_freq_stripped[b]
        oe_ratio[pair] = np.log2(obs_f / exp_f) if obs_f > 0 and exp_f > 0 else -np.inf

    # TF (technical factor): geometric mean of negative O/E ratios — global underdetection correction
    negative_oe = [v for v in oe_ratio.values() if v < 0 and v != -np.inf]
    TF = 2 ** np.mean(negative_oe) if negative_oe else 1.0
    print(f"  Raw O/E ratios: { {p: f'{v:.4f}' for p, v in sorted(oe_ratio.items(), key=lambda x: x[1], reverse=True)} }")
    print(f"  TF: {TF:.4f}")

    # TF-adjusted O/E + Fisher exact test per pair
    adj_oe, fisher_results = {}, {}
    for a, b in combinations(sorted(annots_stripped), 2):
        pair = f"{a}-{b}"
        obs_count = obs_pairs.get(pair, 0)
        obs_f = obs_count / n_total_nc
        adj_exp = TF * annot_freq_stripped[a] * annot_freq_stripped[b]
        adj_oe[pair] = np.log2(obs_f / adj_exp) if obs_f > 0 and adj_exp > 0 else -np.inf
        exp_count = adj_exp * n_total_nc
        _, p = fisher_exact([[obs_count, n_total_nc - obs_count],
                             [max(1, int(round(exp_count))), max(1, int(round(n_total_nc - exp_count)))]],
                            alternative='greater')
        fisher_results[pair] = p

    # Build result table; significance = adj O/E > 0 AND fisher_p < threshold
    result_df = pd.DataFrame({'observed': {p: obs_pairs.get(p, 0) for p in all_pairs},
                              'adj_OE': adj_oe, 'fisher_p': fisher_results}).sort_values('adj_OE', ascending=False)
    result_df['significant'] = (result_df['fisher_p'] < fisher_p) & (result_df['adj_OE'] > 0)
    sig_pairs = result_df[result_df['significant']].index.tolist()
    print(result_df.to_string())
    print(f"Significant hybrid pairs: {sig_pairs}")

    # Final assignment: hybrid cells in significant pairs labeled by pair, else 'Non-hybrid'
    celltype_hybrid = pd.Series('Non-hybrid', index=adata.obs_names)
    for cell in hybrid_mask[hybrid_mask].index:
        pair = hybrid_pairs[cell]
        if pair in sig_pairs:
            celltype_hybrid[cell] = pair
    adata.obs[obs_key_hybrid] = pd.Categorical(celltype_hybrid).remove_unused_categories()
    print(f"\n{obs_key_hybrid} value counts:")
    print(adata.obs[obs_key_hybrid].value_counts())
    
    
def violin_plot(adata, y, x, cats=None, figsize=(11, 3), bw_method=0.5, alpha=0.8, linewidth=1.5, yrange=None, 
                fontsize=15, rotation=45):

    # Determine category order
    if cats is None:
        cats = adata.obs[x].astype('category').cat.categories.tolist()

    # Build per-category value arrays (drop NaN)
    value_list = []
    for cat in cats:
        v = adata.obs.loc[adata.obs[x] == cat, y].dropna().values
        value_list.append(v)

    # Resolve colors from adata.uns['{x}_colors'] if present, else tab20
    ckey = f'{x}_colors'
    if ckey in adata.uns:
        all_cats = adata.obs[x].cat.categories.tolist()
        cmap = dict(zip(all_cats, adata.uns[ckey]))
        colors = [cmap[c] for c in cats]
    else:
        colors = [plt.get_cmap('tab20')(i % 20) for i in range(len(cats))]

    # Plot violins (no extrema markers; KDE bandwidth controlled by bw_method)
    n = len(cats)
    fig, ax = plt.subplots(figsize=figsize)
    vi = ax.violinplot(value_list, showextrema=False, bw_method=bw_method)

    # Style violin bodies
    for i, body in enumerate(vi['bodies']):
        body.set_facecolor(colors[i])
        body.set_edgecolor('gray')
        body.set_alpha(alpha)

    # Mean line per violin (short horizontal segment at violin center)
    bar_width = 0.2
    full_width = n + 0.5
    for i, v in enumerate(value_list):
        if len(v) == 0:
            continue
        xc = i + 1
        xmin_r = (xc - bar_width - 0.25) / full_width
        xmax_r = (xc + bar_width - 0.25) / full_width
        ax.axhline(y=np.mean(v), xmin=xmin_r, xmax=xmax_r, c='k', linewidth=linewidth)

    # Axis styling
    ax.set_xticks(np.arange(1, n + 1))
    ax.set_xticklabels(cats, fontsize=fontsize, rotation=rotation, ha='right' if rotation else 'center')
    ax.set_xlim([0.25, n + 0.75])
    if yrange is not None:
        ax.set_ylim(yrange[0], yrange[1])
    ax.set_ylabel(y, fontsize=fontsize + 2, labelpad=20)
    ax.tick_params(axis='y', labelsize=fontsize + 1)

    plt.tight_layout()
    return fig, ax


def ORA(adata, groupby, group1, group2, species='mouse'):
    group1 = [group1] if isinstance(group1, str) else list(group1)
    group2 = [group2] if isinstance(group2, str) else list(group2)

    # Filter genes (exclude non-coding / mt / ribo if those var columns exist)
    adata_t = adata.copy()
    if 'type' in adata_t.var.columns: adata_t = adata_t[:, adata_t.var['type']=='protein_coding'].copy()
    if 'mt' in adata_t.var.columns:   adata_t = adata_t[:, ~adata_t.var['mt']].copy()
    if 'ribo' in adata_t.var.columns: adata_t = adata_t[:, ~adata_t.var['ribo']].copy()

    # DEG: group1 vs group2 (wilcoxon)
    adata_t = adata_t[adata_t.obs[groupby].isin(group1 + group2)].copy()
    adata_t.obs['_deg'] = np.where(adata_t.obs[groupby].isin(group1), 'group1', 'group2')
    sc.tl.rank_genes_groups(adata_t, groupby='_deg', method='wilcoxon', groups=['group1'], reference='group2')
    deg = pd.DataFrame({'gene': adata_t.uns['rank_genes_groups']['names']['group1'],
                        'pval_adj': adata_t.uns['rank_genes_groups']['pvals_adj']['group1'],
                        'logfoldchange': adata_t.uns['rank_genes_groups']['logfoldchanges']['group1']})
    deg = deg[(deg['pval_adj'] < 0.001) & (deg['logfoldchange'] > 1)]
    if len(deg) == 0:
        raise ValueError("No DEGs passed pval_adj<0.001 and logfc>1")

    # Write inputs, run clusterprofiler.R, cleanup
    out_dir = 'result/ORA'
    os.makedirs(out_dir, exist_ok=True)
    name = '-'.join(group1) + '_' + '-'.join(group2)
    gp = os.path.join(out_dir, 'genelist.csv')
    bp = os.path.join(out_dir, 'background.csv')
    deg['gene'].to_csv(gp, index=False, header=False)
    pd.Series(adata.var_names).to_csv(bp, index=False, header=False)

    r_script = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'clusterprofiler.R')
    res = subprocess.run(['Rscript', r_script, out_dir, name, species], capture_output=True, text=True)
    if res.returncode != 0:
        raise RuntimeError(f"R failed.\nstdout:\n{res.stdout}\nstderr:\n{res.stderr}")
    os.remove(gp); os.remove(bp)
    print(f"Saved: {os.path.join(out_dir, name+'.png')}")
    
    
def rctd_doublet(adata_doublet, adata_ref, key, subsample_frac=1, max_cores=36):

    out_dir = 'result/RCTD'
    os.makedirs(out_dir, exist_ok=True)
    result_path = os.path.join(out_dir, 'rctd_result.csv')
    ref_counts_path = os.path.join(out_dir, 'ref_counts.csv')
    ref_meta_path = os.path.join(out_dir, 'ref_meta.csv')
    query_counts_path = os.path.join(out_dir, 'query_counts.csv')

    # Pre-downsample each type to ≤10000 (deterministic, mirrors RCTD's internal behavior)
    np.random.seed(0)
    idx = []
    for ct in adata_ref.obs[key].unique():
        ct_idx = np.where(adata_ref.obs[key] == ct)[0]
        n = max(int(len(ct_idx) * subsample_frac), min(50, len(ct_idx)))
        if n > 10000:
            print(f"Capping {ct} at 10000 (would have been {n})")
            n = 10000
        idx.extend(np.random.choice(ct_idx, n, replace=False).tolist())
    adata_ref = adata_ref[idx].copy()

    # Export inputs
    ref_X = adata_ref.X.toarray() if issparse(adata_ref.X) else adata_ref.X
    pd.DataFrame(ref_X.T, index=adata_ref.var_names, columns=adata_ref.obs_names).to_csv(ref_counts_path)
    adata_ref.obs[[key]].to_csv(ref_meta_path)

    query_X = adata_doublet.X.toarray() if issparse(adata_doublet.X) else adata_doublet.X
    pd.DataFrame(query_X.T, index=adata_doublet.var_names, columns=adata_doublet.obs_names).to_csv(query_counts_path)
    print(f"Reference: {adata_ref.n_obs} cells, {adata_ref.n_vars} genes")

    # Run R
    r_script = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'RCTD.R')
    cmd = ['Rscript', r_script, ref_counts_path, ref_meta_path, query_counts_path, out_dir, key, str(max_cores)]
    print(f"Running RCTD (max_cores={max_cores})...")
    env = {**os.environ, 'OMP_NUM_THREADS': str(max_cores), 'OPENBLAS_NUM_THREADS': str(max_cores), 'MKL_NUM_THREADS': str(max_cores)}
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, env=env)
    _noise = {'starting worker', 'loaded spacexr', 'Loading required', 'Likelihood value', 'Sigma value'}
    for line in proc.stdout:
        if not any(n in line for n in _noise):
            print(line, end='')
    proc.wait()
    if proc.returncode != 0:
        raise RuntimeError("RCTD failed")

    # Cleanup inputs (keep result)
    for p in [ref_counts_path, ref_meta_path, query_counts_path]:
        if os.path.exists(p): os.remove(p)

    return pd.read_csv(result_path, index_col=0)