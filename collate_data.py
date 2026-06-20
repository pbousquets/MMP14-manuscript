import marimo

__generated_with = "0.15.2"
app = marimo.App(width="medium")


@app.cell
def _():
    import marimo as mo
    import GEOparse
    import os
    import requests
    import gzip
    import pandas as pd
    import scanpy as sc
    import rpy2
    import anndata as ad
    return GEOparse, ad, mo, os, pd, requests, sc


@app.cell
def _(GEOparse, os, requests):
    def download_geo_supp(gse_id, base_outdir):
        """
        Download all supplementary files for a GEO dataset.

        Parameters
        ----------
        gse_id : str
            GEO accession (e.g., "GSE143437").
        base_outdir : str
            Base output directory. A folder named after gse_id will be created inside.
        """

        # Prepare output folder
        outdir = os.path.join(base_outdir, gse_id)
        os.makedirs(outdir, exist_ok=True)

        # Load GEO metadata
        gse = GEOparse.get_GEO(gse_id, destdir=".")

        # Collect supplementary files
        urls = gse.metadata.get("supplementary_file", [])
        if not urls or all(u.strip() == "" for u in urls):
            print(f"No supplementary files listed for {gse_id}.")
            return outdir

        for url in urls:
            if url and url.strip():
                # switch ftp:// → https://
                url = url.replace("ftp://", "https://")
                filename = os.path.join(outdir, os.path.basename(url))

                if os.path.exists(filename):
                    print(f"Skipping {filename} (already downloaded)")
                    continue

                print(f"Downloading {url} -> {filename}")
                r = requests.get(url, stream=True)
                r.raise_for_status()
                with open(filename, "wb") as f:
                    for chunk in r.iter_content(chunk_size=8192):
                        f.write(chunk)

        print(f"All supplementary files saved in {outdir}")
        return outdir
    return (download_geo_supp,)


@app.cell
def _(pd):
    def load_table(path, sep="\t"):
        """Read gzipped or plain text table into pandas DataFrame."""
        return pd.read_csv(path, sep=sep, index_col=0)
    return


@app.cell
def _(ad, pd):
    def make_anndata(expr_path, meta_path):
        """
        Reads expression and metadata to create a properly formatted AnnData object.

        Assumes the expression matrix is a text file (genes x cells) and
        the metadata is a text file with cell information.
        """
        # 1. Read the expression matrix (genes are rows, cells are columns)
        # Use index_col=0 to set the gene names as the index.
        expr_df = pd.read_csv(expr_path, compression='gzip', sep='\t', index_col=0)

        # 2. Transpose the matrix to get the required (cells x genes) format
        expr_df = expr_df.T

        # If there's no metadata, create a basic AnnData object
        if meta_path is None:
            print(f"Warning: No metadata found for {expr_path}. Creating AnnData object without metadata.")
            return ad.AnnData(expr_df)

        # 3. Read the metadata
        meta_df = pd.read_csv(meta_path, sep='\t', index_col=0) # Assuming the first column contains cell barcodes

        # 4. Align the dataframes: This is a critical step!
        # Find the common cells (barcodes) between expression and metadata
        common_cells = expr_df.index.intersection(meta_df.index)

        if len(common_cells) == 0:
            print(f"Warning: No common cells found between {expr_path} and {meta_path}. Check barcode formats.")
            # Return an empty AnnData object but with correct columns from metadata
            return ad.AnnData(obs=meta_df.loc[[]], var=pd.DataFrame(index=expr_df.columns))

        # Reindex both dataframes to ensure they have the same cells in the same order
        expr_df_aligned = expr_df.loc[common_cells]
        meta_df_aligned = meta_df.loc[common_cells]

        # 5. Create the AnnData object
        adata = ad.AnnData(X=expr_df_aligned, obs=meta_df_aligned)

        return adata
    return (make_anndata,)


@app.cell
def _(download_geo_supp):
    OUTDIR = "/home/pbousquets/mmp14/2025/data"
    GEOS = ["GSE138826", "GSE143435", "GSE143437"]
    NEED_DOWNLOAD = False
    for geo in GEOS:
        if NEED_DOWNLOAD:
            download_geo_supp(geo, OUTDIR)
    return (OUTDIR,)


@app.cell
def _(make_anndata, os):
    def load_all_datasets(base_dir):
        datasets = {}
        for gse in os.listdir(base_dir):
            gse_dir = os.path.join(base_dir, gse)
            if not os.path.isdir(gse_dir):
                continue

            expr_files = [f for f in os.listdir(gse_dir) if "rawdata" in f]
            meta_files = [f for f in os.listdir(gse_dir) if "metadata" in f]

            adatas = []
            for expr_file in expr_files:
                expr_path = os.path.join(gse_dir, expr_file)
                meta_path = expr_path.replace("rawdata", "metadata")
                adata = make_anndata(expr_path, meta_path)
                adatas.append((expr_file, adata))

            datasets[gse] = dict(adatas)

        return datasets
    return (load_all_datasets,)


@app.cell
def _(OUTDIR, load_all_datasets, mo):
    with mo.cache("get_data"):
        datasets = load_all_datasets(OUTDIR)
    return (datasets,)


@app.cell
def _(ad, datasets):
    import rpy2.robjects as ro
    from rpy2.robjects import pandas2ri, conversion

    readRDS = ro.r['readRDS']
    r_obj = readRDS("/home/pbousquets/mmp14/2025/data/GSE138826/GSE138826_regen_data.rds")
    rna_obj = r_obj.rx2("RNA")

    with conversion.localconverter(ro.default_converter + pandas2ri.converter):
        adata = ad.AnnData(
                X=ro.conversion.rpy2py(rna_obj.do_slot("data")).T,
                obs=ro.conversion.rpy2py(rna_obj.do_slot("varMetadata"))
            )
        datasets["GSE138826"] = {"GSE138826_regen_data.rds": adata}
    return


@app.cell
def _(datasets):
    datasets
    return


@app.cell
def _(datasets):
    datasets["GSE138826"]["GSE138826_regen_data.rds"].obs
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""## Quick QC""")
    return


@app.cell
def _(datasets, sc):
    for study in datasets:
        for _key in datasets[study]:
            datasets[study][_key].var_names_make_unique()
            sc.pp.filter_cells(datasets[study][_key], min_genes=200)
            sc.pp.filter_genes(datasets[study][_key], min_cells=3)
    
            datasets[study][_key].var['mt'] = datasets[study][_key].var_names.str.startswith('mt-')
            datasets[study][_key].var['rb'] = datasets[study][_key].var_names.str.startswith(('Rpl', 'Rps'))
            sc.pp.calculate_qc_metrics(datasets[study][_key], qc_vars=['mt'], percent_top=None, log1p=False, inplace=True)
            sc.pp.calculate_qc_metrics(datasets[study][_key], qc_vars=['rb'], percent_top=None, log1p=False, inplace=True)
            sc.pp.calculate_qc_metrics(datasets[study][_key], qc_vars=['mt', 'rb'], inplace=True, percent_top=[20], log1p=True)
    return


@app.cell
def _(ad):
    def merge_anndata_from_dict(datasets):
        """
        Merges a nested dictionary of AnnData objects into a single object.

        - Iterates correctly through the nested dictionary structure.
        - Adds a 'study' column to .obs based on the top-level dictionary key (GSE ID).
        - Creates a new harmonized 'cell_type' column from 'cell_annotation' or 'metacluster'
          without modifying the original columns.
        """
        adata_list = []

        # Correctly iterate through the nested dictionary:
        # study_id will be 'GSE143437', 'GSE138826', etc.
        # file_dict will be the inner dictionary mapping filenames to AnnData objects.
        for study_id, file_dict in datasets.items():
            for filename, adata in file_dict.items():

                # Create a copy to avoid modifying the original objects in your dictionary
                adata_copy = adata.copy()

                # 1. Add the top-level key as a 'study' column
                adata_copy.obs['study'] = study_id

                # 2. Create the new, harmonized 'cell_type' column
                # This leaves the original 'metacluster' and 'cell_annotation' columns untouched.
                if study_id == 'GSE138826':
                    # For this study, the cell type info is in 'metacluster'
                    adata_copy.obs['cell_type'] = adata_copy.obs['metacluster']
                else:
                    # For all other studies, it's in 'cell_annotation'
                    adata_copy.obs['cell_type'] = adata_copy.obs['cell_annotation']

                # Also, standardize 'percent.mito' if it exists
                if 'percent.mito' in adata_copy.obs.columns:
                    adata_copy.obs.rename(columns={'percent.mito': 'percent_mito'}, inplace=True)

                adata_list.append(adata_copy)

        if not adata_list:
            return None

        # 3. Concatenate all the prepared AnnData objects
        merged_adata = ad.concat(
            adata_list,
            axis=0,          # Stack rows (cells)
            join='outer',    # Keep all columns from all objects
            label='batch',   # Add a 'batch' column to track original list index
            index_unique='-' # Ensure cell barcodes are unique across batches
        )

        return merged_adata
    return (merge_anndata_from_dict,)


@app.cell
def _(datasets, merge_anndata_from_dict):
    merged_adata = merge_anndata_from_dict(datasets)
    return (merged_adata,)


@app.cell
def _(merged_adata, sc):
    sc.pl.violin(merged_adata, ['n_genes', 'total_counts', 'pct_counts_in_top_20_genes'], jitter=0.4, groupby='sampleID', rotation=90, stripplot=False)
    sc.pl.violin(merged_adata, ['n_genes', 'total_counts', 'pct_counts_in_top_20_genes'], jitter=0.4, groupby='study', rotation=90, stripplot=False)
    return


@app.cell
def _(merged_adata, sc):
    sc.pl.violin(merged_adata, ['pct_counts_mt','pct_counts_rb'],
                 jitter=0.4, groupby = 'sampleID', rotation = 90,stripplot=False)
    return


@app.cell
def _():
    import seaborn as sns
    import matplotlib.pyplot as plt

    def plot_dist(adata, x, xlab,  hue = "sampleID",vline = 1000, xlim = 30000):
        _ax = sns.displot(adata.obs, x=x, kind='kde', hue=hue, bw_adjust=0.25)
        plt.axvline(vline, 0, 1, color='purple')
        plt.xlim(0, xlim)
        plt.title(xlab)
        plt.show()
    return plot_dist, plt, sns


@app.cell
def _(merged_adata, plot_dist):
    plot_dist(merged_adata, 'n_genes', vline=600, xlim=8000, xlab='number of genes displot')
    return


@app.cell
def _(merged_adata, plot_dist):
    plot_dist(merged_adata, 'total_counts', vline=600, xlim=20000, xlab='number of counts displot')
    return


@app.cell
def _(datasets, sc):
    for _study in datasets:
        for __key in datasets[_study]:
            sc.pp.filter_cells(datasets[_study][__key], min_genes=200)
            sc.pp.filter_cells(datasets[_study][__key], min_counts=400)
            sc.pp.filter_genes(datasets[_study][__key], min_cells=3)
    return


@app.cell
def _(merged_adata, plot_dist):
    plot_dist(merged_adata, 'pct_counts_mt', vline=0, xlim=10, xlab='number of counts displot')
    return


@app.cell
def _(datasets, plt):
    def plot_barcodes(datasets):
        for _study in datasets:
            _x = 0
            for _key in datasets[_study]:
                _x = _x + 1
                count_data = datasets[_study][_key].obs['total_counts'].copy()
                count_data.sort_values(inplace=True, ascending=False)
                order = range(1, len(count_data) + 1)
                _ax = plt.semilogy(order, count_data, 'd', label=_key)
                plt.gca().axhline(1000, 0, 1, color='red')
                plt.xlabel('Barcode rank', fontsize=12)
                plt.ylabel('Count depth', fontsize=12)
                plt.tick_params(labelsize=12)
                plt.title('Counts and barcode distribution')
                plt.legend(loc='upper right')
                plt.show()

    plot_barcodes(datasets)
    return


@app.cell
def _(merged_adata, pd):
    _temp = pd.DataFrame(merged_adata.obs['sampleID'])
    _temp['barcodes'] = list(merged_adata.obs.index)
    count = _temp.groupby(['sampleID']).count()
    count['sampleID'] = count.index
    count
    return (count,)


@app.cell
def _(count, plt, sns):
    _ax = sns.barplot(data=count, x='sampleID', y='barcodes')
    sns.despine()
    plt.xticks(rotation=70)
    _ax.set_title('Number of cells before filtering', fontsize=15)
    return


@app.cell
def _():
    import numpy as np 
    from scipy.stats import median_abs_deviation

    def is_outlier(adata, metric: str, nmads: int):
        M = adata.obs[metric]
        outlier = (M < np.median(M) - nmads * median_abs_deviation(M)) | (
            np.median(M) + nmads * median_abs_deviation(M) < M
        )
        return outlier
    return (is_outlier,)


@app.cell
def _(adatas_dict, datasets, is_outlier):
    for _study in datasets:
        for _key in datasets[_study]:
            datasets[_study][_key].obs['outlier'] = is_outlier(datasets[_study][_key], 'log1p_total_counts', 5) | is_outlier(datasets[_study][_key], 'log1p_n_genes_by_counts', 5) | is_outlier(datasets[_study][_key], 'pct_counts_in_top_20_genes', 5)
            datasets[_study][_key].obs.outlier.value_counts()
            datasets[_study][_key].obs['mt_outlier'] = is_outlier(datasets[_study][_key], 'pct_counts_mt', 3) | (datasets[_study][_key].obs['pct_counts_mt'] > 8)
            adatas_dict[_key].obs.mt_outlier.value_counts()
    return


@app.cell
def _(datasets, merge_anndata_from_dict):
    merged_adata2 = merge_anndata_from_dict(datasets)
    return (merged_adata2,)


@app.cell
def _(merged_adata2, plot_dist):
    plot_dist(merged_adata2, 'total_counts', vline=600, xlim=20000, xlab='number of counts displot')
    return


@app.cell
def _(merged_adata2, plot_dist):
    plot_dist(merged_adata2, 'n_genes', vline=600, xlim=8000, xlab='number of genes displot')
    return


@app.cell
def _(merged_adata2, sc):
    sc.pl.violin(merged_adata2, ['pct_counts_mt','pct_counts_rb'],
                 jitter=0.4, groupby = 'sampleID', rotation = 90,stripplot=False)
    return


@app.cell
def _(datasets):
    def get_common_genes(datasets):
        """
        Finds the set of common genes present in all AnnData objects
        within a nested dictionary.
        """
        list_of_gene_sets = []

        # Iterate through each AnnData object and collect its gene names
        for study_id, file_dict in datasets.items():
            for filename, adata in file_dict.items():
                print(f"Found {len(adata.var_names)} genes in {study_id} ({filename})")
                list_of_gene_sets.append(set(adata.var_names))

        # If there are no datasets, return an empty set
        if not list_of_gene_sets:
            return set()

        # Find the intersection of all sets of genes
        common_genes = set.intersection(*list_of_gene_sets)

        return common_genes

    # --- How to run it ---
    common_genes = get_common_genes(datasets)

    # --- Check the result ---
    print(f"\nNumber of common genes across ALL datasets: {len(common_genes)}")
    return


@app.cell
def _(merged_adata2, pd):
    # Create a copy to ensure the original merged_adata is not modified in an unexpected way
    adata_to_save = merged_adata2.copy()

    # Iterate over all columns in the observation metadata
    for col in adata_to_save.obs.columns:
        # Check if the column is of 'object' or 'category' dtype, which are candidates for mixed types
        if adata_to_save.obs[col].dtype == 'object' or isinstance(adata_to_save.obs[col].dtype, pd.CategoricalDtype):
            # Convert the entire column to string type. This handles NaN, None, numbers, etc.
            adata_to_save.obs[col] = adata_to_save.obs[col].astype(str)

    print("Converted object and category columns in .obs to string type to prevent save error.")
    return (adata_to_save,)


@app.cell
def _(OUTDIR, adata_to_save, os):
    output_file = os.path.join(OUTDIR, "merged_muscle_regeneration_atlas_new.h5ad")

    adata_to_save.write_h5ad(output_file, compression='gzip')
    return


if __name__ == "__main__":
    app.run()
