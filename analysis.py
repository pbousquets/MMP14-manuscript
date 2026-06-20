import marimo

__generated_with = "0.15.2"
app = marimo.App(width="medium")


@app.cell
def _():
    import scipy
    import marimo as mo
    import anndata as ad
    import scanpy as sc
    import scanpy.external as sce  # scrublet wrapper
    import scvi        # integration
    import numpy as np
    import seaborn as sns
    import matplotlib.pyplot as plt
    import os
    return ad, mo, np, os, plt, sc, scvi, sns


@app.cell
def _(ad):
    OUTDIR = "/sas/pbousquets/mmp14/2025/results"
    adata_orig = ad.read_h5ad("/sas/pbousquets/mmp14/2025/data/merged_muscle_regeneration_atlas_new.h5ad")
    adata_orig
    return OUTDIR, adata_orig


@app.cell
def _(adata_orig):
    adata = adata_orig.copy()
    return (adata,)


@app.cell
def _(adata):
    adata.obs_names_make_unique()
    return


@app.cell
def _(adata, np):
    adata.X = np.nan_to_num(adata.X, nan=0)
    return


@app.cell
def _(adata):
    adata.layers["counts"] = adata.X.copy()
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""## QC""")
    return


@app.cell
def _(mo):
    mo.md(
        r"""
    adata.var["mt"] = adata.var_names.str.startswith("mt-", )
    adata.var["ribo"] = adata.var_names.str.startswith(("Rpl", "Rps"))
    sc.pp.calculate_qc_metrics(
        adata, qc_vars=["mt", "ribo"], inplace=True, log1p=True, 
    )
    """
    )
    return


@app.cell
def _(adata, sc):
    sc.pl.violin(
        adata, 
        ["n_genes_by_counts", "total_counts", "pct_counts_mt"],
        jitter=0.4,
        multi_panel=True,
    )
    return


@app.cell
def _(mo):
    mo.md(
        r"""
    sc.pp.filter_cells(adata, min_genes=100)
    sc.pp.filter_genes(adata, min_cells=3)
    """
    )
    return


@app.cell
def _(adata, sns):
    sns.jointplot(data=adata.obs, 
                 x="log1p_total_counts", 
                 y="log1p_n_genes_by_counts", 
                 kind="hex") 
    return


@app.cell
def _(adata, plt, sns):
    g = sns.FacetGrid(adata.obs, col="study", col_wrap=3, sharex=False, sharey=False)
    g.map_dataframe(
        sns.histplot,
        x="log1p_total_counts",
        y="log1p_n_genes_by_counts",
        bins=50,
        pmax=0.9,  # cap color scale for visibility
        cbar=True
    )
    plt.show()
    return


@app.cell
def _(adata, sc):
    sc.pl.scatter(adata, "total_counts", "n_genes_by_counts", color="study")
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""### Doublet detection""")
    return


@app.cell
def _(adata, np):
    adata.obs["sample"] = np.where(adata.obs["sampleID"]=="nan", 
                                   adata.obs["timepoint"], 
                                   adata.obs["sampleID"])
    return


@app.cell
def _(adata, sc):
    sc.pp.scrublet(adata, batch_key="sample")
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(
        r"""
    ## Normalization

    I changed to Seurat flavour, which uses raw counts. Thus, I do `highly_variable_genes step first`, then the normalization.
    """
    )
    return


@app.cell
def _(adata, sc):
    sc.pp.highly_variable_genes(adata, n_top_genes=7000, flavor='seurat_v3', batch_key="sample")
    sc.pl.highly_variable_genes(adata)
    return


@app.cell
def _(adata, sc):
    # Normalizing to median total counts
    sc.pp.normalize_total(adata)
    # Logarithmize the data
    sc.pp.log1p(adata)
    return


@app.cell
def _():
    ## Feature selection
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""## Dimensionality reduction""")
    return


@app.cell
def _(adata, sc):
    sc.tl.pca(adata)
    sc.pl.pca_variance_ratio(adata, n_pcs=50, log=True)
    return


@app.cell
def _(adata, sc):
    sc.pl.pca(
        adata,
        color=["sample", "sample", "study", "study", "pct_counts_mt", "pct_counts_mt"],
        dimensions=[(0, 1), (2, 3), (0, 1), (2, 3), (0, 1), (2, 3)],
        ncols=2,
        size=2,
    )
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""### Nearest neighbours""")
    return


@app.cell
def _(adata, sc):
    sc.pp.neighbors(adata)
    return


@app.cell
def _(adata, sc):
    sc.tl.umap(adata)
    return


@app.cell
def _(adata, sc):
    sc.pl.umap(
        adata,
        color=["sample", "study", "predicted_doublet", "doublet_score"],
        ncols=2,
        size=2,
    )
    return


@app.cell
def _(OUTDIR, adata, os):
    adata.write_h5ad(os.path.join(OUTDIR, "annotated_data.h5ad"), compression='gzip')
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""## Integration""")
    return


@app.cell
def _(adata):
    adata.obs["sample"].unique()
    return


@app.cell
def _(adata, scvi):
    scvi.model.SCVI.setup_anndata(adata, layer="counts", batch_key="study", categorical_covariate_keys=["sample"])
    model = scvi.model.SCVI(adata, n_layers=2, n_latent=30, gene_likelihood="nb")
    model.train(max_epochs=250, batch_size=2048)
    return (model,)


@app.cell
def _(model, plt):
    losses = model.history['elbo_train']

    plt.plot(range(1, len(losses) + 1), losses, label="Training ELBO")
    plt.xlabel("Epoch")
    plt.ylabel("ELBO")
    plt.title("Training loss curve")
    plt.legend()
    plt.show()
    return


@app.cell
def _(adata, model):
    SCVI_LATENT_KEY = "X_scVI"
    adata.obsm[SCVI_LATENT_KEY] = model.get_latent_representation()
    return (SCVI_LATENT_KEY,)


@app.cell
def _(SCVI_LATENT_KEY, adata, sc):
    sc.pp.neighbors(adata, use_rep=SCVI_LATENT_KEY)
    sc.tl.leiden(adata, resolution = 2)
    return


@app.cell
def _(adata, sc):
    sc.tl.umap(adata, min_dist=0.3)
    sc.pl.umap(
        adata,
        color=["batch", "leiden"],
        frameon=False,
        ncols=1,
    )
    return


@app.cell
def _(adata, sc):
    sc.pl.umap(
        adata,
        color=["sample", "study", "predicted_doublet", "doublet_score", "cell_annotation", "metacluster"],
        ncols=2,
        size=2,
    )
    return


@app.cell
def _(adata, sc):
    sc.pl.umap(
        adata,
        color=["total_counts"],
        ncols=1,
        size=2,
    )
    return


@app.cell
def _(adata, sc):
    sc.pl.umap(
        adata,
        color=["cell_annotation", "metacluster"],
        ncols=1,
        size=2,
    )
    return


@app.cell
def _(adata, plt):
    adata.obs['doublet_score'].hist(bins=100)
    plt.xlabel('doublet_score'); plt.ylabel('cells'); plt.show()

    # per-cluster doublet fraction (if you already have leiden clustering)
    if 'leiden' in adata.obs.columns:
        df = adata.obs.groupby('leiden')['predicted_doublet'].agg(['sum','count'])
        df['frac_doublets'] = df['sum'] / df['count']
    return (df,)


@app.cell
def _(df):
    clusters_to_remove = df[df['frac_doublets'] > 0.1].index.tolist()
    return (clusters_to_remove,)


@app.cell
def _(adata, clusters_to_remove):
    adata_clean = adata[~adata.obs['leiden'].isin(clusters_to_remove)].copy()
    mask_highscore = (adata_clean.obs['predicted_doublet'].astype(bool)) | (adata_clean.obs['doublet_score'] >= 0.15)
    adata_clean = adata_clean[~mask_highscore].copy()
    print(f"Removed additional {mask_highscore.sum()} high-score doublets")
    return (adata_clean,)


@app.cell
def _(adata_clean):
    adata_clean.obs['doublet_score'].hist(bins=100)
    return


@app.cell
def _(adata_clean, sc):
    sc.pp.filter_cells(adata_clean, min_genes=100)
    sc.pp.filter_genes(adata_clean, min_cells=3)
    return


@app.cell
def _(adata_clean, sc):
    # Store raw counts for scVI
    adata_clean.X = adata_clean.layers["counts"]

    # For visualization and marker-based work
    sc.pp.normalize_total(adata_clean, target_sum=1e4)
    sc.pp.log1p(adata_clean)
    adata_clean.raw = adata_clean  # store normalized version
    return


@app.cell
def _(adata_clean, sc):
    sc.pp.highly_variable_genes(adata_clean, n_top_genes=7000, flavor='seurat_v3', batch_key="sample")
    sc.pl.highly_variable_genes(adata_clean)
    return


@app.cell
def _(adata_clean, scvi):
    scvi.model.SCVI.setup_anndata(
        adata_clean,
        layer="counts",
         batch_key="study", categorical_covariate_keys=["sample"]
    )

    model2 = scvi.model.SCVI(
        adata_clean,
        n_layers=2,
        n_latent=30,
        gene_likelihood="nb"
    )
    model2.train(max_epochs=250)
    model2.history["elbo_train"].plot()
    return (model2,)


@app.cell
def _(adata_clean, model2):
    adata_clean.obsm["X_scVI"] = model2.get_latent_representation()
    return


@app.cell
def _(adata_clean, sc):
    sc.pp.neighbors(adata_clean, use_rep="X_scVI", n_neighbors=15)
    sc.tl.leiden(adata_clean)
    sc.tl.umap(adata_clean)
    return


@app.cell
def _(adata_clean, sc):
    sc.tl.umap(adata_clean, min_dist=0.3)
    sc.pl.umap(
        adata_clean,
        color=["batch", "leiden"],
        frameon=False,
        ncols=1,
    )
    return


@app.cell
def _(adata_clean, sc):
    sc.pl.umap(
        adata_clean,
        color=["sample", "study", "predicted_doublet", "doublet_score", "cell_annotation", "metacluster"],
        ncols=2,
        size=2,
    )
    return


@app.cell
def _(adata_clean, sc):
    sc.pl.umap(
        adata_clean,
        color=["cell_annotation", "metacluster"],
        ncols=1,
        size=2,
    )
    return


@app.cell
def _(OUTDIR, adata_clean, os):
    adata_clean.write_h5ad(os.path.join(OUTDIR, "annotated_data_with_integration_300.h5ad"), compression='gzip')
    return


@app.cell
def _(adata_clean):
    import pandas as pd
    ct = pd.crosstab(adata_clean.obs['leiden'], adata_clean.obs['cell_annotation'])
    ct_meta = pd.crosstab(adata_clean.obs['leiden'], adata_clean.obs['metacluster'])
    # 2. Combine info into a single DataFrame
    composition = pd.concat([ct, ct_meta], axis=1)
    composition['total'] = composition.sum(axis=1)
    composition = composition.div(composition['total'], axis=0)

    # 3. Identify clusters enriched for the desired labels
    # Define your target categories
    target_labels = ['MuSCs and progenitors', 'MuSC']

    # Get clusters where either label represents >20% (adjust threshold as needed)
    enriched_clusters = composition[
        (composition[target_labels].fillna(0).sum(axis=1) > 0.2)
    ].index.tolist()
    enriched_clusters
    adata_subset = adata_clean[adata_clean.obs['leiden'].isin(enriched_clusters)].copy()
    return adata_subset, pd


@app.cell
def _(adata_subset):
    adata_subset
    return


@app.cell
def _(adata_clean, adata_subset, sc):
    sc.pp.neighbors(adata_clean, use_rep="X_scVI", n_neighbors=15)
    sc.tl.umap(adata_subset)
    return


@app.cell
def _(adata_subset, sc):
    sc.tl.leiden(adata_subset, resolution=.3, key_added="leiden_recluster")
    return


@app.cell
def _(adata_subset, sc):
    # 6. Visualize reclustering and marker expression
    sc.pl.umap(adata_subset, 
               color=["leiden_recluster"],
               title="Reclustering of MuSC-enriched clusters")
    return


@app.cell
def _(adata_subset, sc):
    # 6. Visualize reclustering and marker expression
    sc.pl.umap(adata_subset, 
               color=["sample", "study", "predicted_doublet", "doublet_score", "cell_annotation", "metacluster", "timepoint", "injury"],
               title="Reclustering of MuSC-enriched clusters")
    return


@app.cell
def _(adata_subset, sc):
    genes_of_interest = ["Mmp14", "Pax7", "Calcr", "Cd34", "Spry1", "Myod1", "Hes1", "Myf5", "Ran", "Myog", "Cdc20", "Btg2", "Cdk1", "Cdkn1c"]
    sc.pl.umap(adata_subset, color=genes_of_interest, 
                   frameon=False,          # cleaner look
        ncols=4,                # number of plots per row
        wspace=0.4, hspace=0.4, # spacing between plots
        size=100,                # larger dots (adjust 10–40)
        title=genes_of_interest,
        cmap='viridis')
    return


@app.cell
def _(adata_subset, sc):
    cluster_labels = {
        "1": "Activated MuSCs",
        "0": "Early-activated MuSCs (eA)",
        "3": "Quiescent MuSCs (cQ)",
        "2": "Commited progenitors"
    }

    adata_subset.obs["MuSC_state"] = adata_subset.obs["leiden_recluster"].map(cluster_labels)
    adata_subset.obs["MuSC_state"] = (
        adata_subset.obs["MuSC_state"]
        .astype("category")
        .cat.reorder_categories(["Quiescent MuSCs (cQ)", "Early-activated MuSCs (eA)", "Activated MuSCs", "Commited progenitors"])
    )

    toplot=["MuSC_state", "Pax7", "Btg2", "Cdk1", "Cdc20", "Myog", "Cdkn1c", "Mmp14"]
    sc.pl.umap(
        adata_subset,
        color=toplot,
        frameon=False,          # cleaner look
        ncols=4,                # number of plots per row
        wspace=0.4, hspace=0.4, # spacing between plots
        size=100,                # larger dots (adjust 10–40)
        title=toplot,
        cmap='viridis',
    )
    return (toplot,)


@app.cell
def _(adata_subset, sc):
    toplot2=["MuSC_state", "Cd34", "Spry1", "Calcr"]
    sc.pl.umap(
        adata_subset,
        color=toplot2,
        frameon=False,          # cleaner look
        ncols=4,                # number of plots per row
        wspace=0.4, hspace=0.4, # spacing between plots
        size=100,                # larger dots (adjust 10–40)
        title=toplot2,
        cmap='viridis',
    )
    return


@app.cell
def _(adata_subset, sc, toplot):
    dp = sc.pl.dotplot(
        adata_subset,
        var_names=toplot[1:],
        groupby="MuSC_state",
        standard_scale="var",
        color_map="Reds",
        swap_axes=False,
        figsize=(8, 1.5),
        return_fig=True
    )
    dp.style(dot_edge_color='black', dot_edge_lw=.8)
    dp.show()
    return


@app.cell
def _(adata):
    adata.obs['timepoint'].value_counts()
    adata.obs['injury'].value_counts()
    return


@app.cell
def _(adata_subset, sc):
    sc.pl.umap(
        adata_subset[adata_subset.obs["timepoint"] != "nan"],
        color="timepoint",
        title="Timepoint",
        palette="tab10",
        frameon=False,
        size=100
    )
    return


@app.cell
def _(adata_subset, sc):
    # UMAP by injury, excluding "nan" strings
    sc.pl.umap(
        adata_subset[adata_subset.obs["injury"] != "nan"],
        color="injury",
        title="Injury",
        palette="Set2",
        frameon=False,
        size=100
    )
    return


@app.cell
def _(adata_subset, pd, plt):
    ct_time = pd.crosstab(adata_subset.obs['MuSC_state'], adata_subset.obs['timepoint'])
    ct_time = ct_time.div(ct_time.sum(axis=1), axis=0)  # convert to fractions

    ct_time.plot.bar(stacked=True, figsize=(6,4), colormap='tab10')
    plt.ylabel('Fraction of cells')
    plt.title('Cluster composition by timepoint')
    plt.legend(bbox_to_anchor=(1.05, 1), loc='upper left')
    plt.tight_layout()
    plt.show()
    return


@app.cell
def _(adata_subset, pd, plt):
    # Injury composition by cluster
    ct_injury = pd.crosstab(adata_subset.obs['MuSC_state'], adata_subset.obs['injury'])
    ct_injury = ct_injury.div(ct_injury.sum(axis=1), axis=0)

    ct_injury.plot.bar(stacked=True, figsize=(6,4), colormap='Set2')
    plt.ylabel('Fraction of cells')
    plt.title('Cluster composition by injury')
    plt.legend(bbox_to_anchor=(1.05, 1), loc='upper left')
    plt.tight_layout()
    plt.show()
    return


@app.cell
def _(adata_subset, sc):
    for cat in adata_subset.obs['timepoint'].cat.categories:
        sc.pl.umap(
            adata_subset[adata_subset.obs['timepoint'] == cat],
            color='leiden_recluster',
            title=f"Clusters within {cat}",
            frameon=False,
            size=85
        )
    return


@app.cell
def _(adata_subset, sc):
    for cat2 in adata_subset.obs['injury'].cat.categories:
        sc.pl.umap(
            adata_subset[adata_subset.obs['injury'] == cat2],
            color='leiden_recluster',
            title=f"Clusters within {cat2}",
            frameon=False,
            size=85
        )
    return


@app.cell
def _(adata_subset):
    adata_subset.obs["timepoint"].value_counts()
    return


@app.cell
def _(adata_subset, sc):
    adata_pseudot = adata_subset.copy()
    X_scVI = adata_pseudot.obsm["X_scVI"]
    sc.pp.neighbors(adata_pseudot, use_rep="X_scVI", n_neighbors=15)
    sc.tl.diffmap(adata_pseudot)
    return (adata_pseudot,)


@app.cell
def _(adata_pseudot, sc):
    sc.pl.diffmap(adata_pseudot, color="study", components=["1,2"])
    return


@app.cell
def _(adata_pseudot, sc):
    sc.pl.diffmap(adata_pseudot, color="MuSC_state", components=["2,3"])
    return


@app.cell
def _(adata_pseudot):
    root_ix = adata_pseudot.obsm["X_diffmap"][:, 2].argmin()  # if DC3 is column index 2
    adata_pseudot.uns["iroot"] = root_ix
    return


@app.cell
def _(adata_pseudot, sc):
    sc.tl.dpt(adata_pseudot)
    sc.pl.scatter(
        adata_pseudot,
        basis="diffmap",
        color="dpt_pseudotime",
        components=[1,2]
    )
    return


@app.cell
def _(adata_pseudot, sc):
    markers = ["Pax7", "Btg2", "Cdc20", "Mmp14", "Myog"]  # adjust to your dataset
    sc.pl.scatter(
        adata_pseudot,
        basis="diffmap",
        color=markers,
        components=[1,2]
    )

    return (markers,)


@app.cell
def _(adata_pseudot, np, sc):
    # Extract quiescent cells (cQ)
    quiescent_cells = adata_pseudot[adata_pseudot.obs["MuSC_state"] == "Quiescent MuSCs (cQ)"].obs_names

    #marker_gene = 'Btg2'
     # returns integer index
    #start_cell2 = adata_pseudot.obs.index[start_cell2]



    root_ix2 = (adata_pseudot.obs_names.get_indexer(
        [quiescent_cells[np.argmin(adata_pseudot[quiescent_cells].obsm["X_diffmap"][:, 0])]]
    ))[0]

    #root_ix2 = adata_pseudot.obs_vector(marker_gene).argmax() 

    # Store the integer index in the AnnData object
    adata_pseudot.uns["iroot"] = root_ix2

    # Run DPT
    sc.tl.dpt(adata_pseudot)
    return


@app.cell
def _(adata_pseudot, sc):
    sc.pl.scatter(
        adata_pseudot,
        basis="diffmap",
        color="dpt_pseudotime",
        components=[1,2]
    )
    return


@app.cell
def _(adata_pseudot, pd):
    import palantir
    expr_df = pd.DataFrame(
        adata_pseudot.X.toarray() if hasattr(adata_pseudot.X, "toarray") else adata_pseudot.X,
        index=adata_pseudot.obs_names,
        columns=adata_pseudot.var_names
    )

    latent = adata_pseudot.obsm["X_scVI"]
    latent = latent.toarray() if hasattr(latent, "toarray") else latent

    expr_df = pd.DataFrame(
        latent,
        index=adata_pseudot.obs_names,
        columns=[f"scVI_{i}" for i in range(latent.shape[1])]
    )
    return (palantir,)


@app.cell
def _(adata_pseudot):
    #start_cell = adata_pseudot.obs_names[root_ix2]
    start_cell = adata_pseudot.obs['dpt_pseudotime'].idxmin()

    return (start_cell,)


@app.cell
def _(adata_pseudot):
    adata_pseudot.obs[['MuSC_state', 'dpt_pseudotime']]
    return


@app.cell
def _(adata_pseudot):
    def get_terminals(adata_pseudot, target_states = ['Activated MuSCs', 'Commited progenitors'], group = "MuSC_state", pseudot = "dpt_pseudotime"):
        df = adata_pseudot.obs[[group, pseudot]]
        terminal_cells = {}
    
        for state in target_states:
            sub = df[df[group] == state]
            if sub.empty:
                terminal_cells[state] = []
                continue
            max_pt = sub[pseudot].max()
            terminal_cells[state] = sub.index[sub[pseudot] == max_pt].tolist()
    
        return terminal_cells

    terminal_cells = get_terminals(adata_pseudot, target_states = ['Activated MuSCs', 'Commited progenitors'], group = "MuSC_state", pseudot = "dpt_pseudotime")
    return (terminal_cells,)


@app.cell
def _(terminal_cells):
    terminal_cells
    return


@app.cell
def _(adata_pseudot, palantir):
    dm_res = palantir.utils.run_diffusion_maps(adata_pseudot, n_components=5, pca_key = "X_scVI")
    ms_data = palantir.utils.determine_multiscale_space(dm_res)
    return (ms_data,)


@app.cell
def _(adata_pseudot, palantir):
    imputed_X = palantir.utils.run_magic_imputation(adata_pseudot)
    return


@app.cell
def _(adata_pseudot, markers, plt, sc):
    sc.pl.embedding(
        adata_pseudot,
        basis="umap",
        layer="MAGIC_imputed_data",
        color=markers,
        frameon=False,
    )
    plt.show()
    return


@app.cell
def _(adata_pseudot, palantir, plt):
    palantir.plot.plot_diffusion_components(adata_pseudot)
    plt.show()

    return


@app.cell
def _(terminal_cells):
    terminal_cells.values()
    return


@app.cell
def _(ms_data, palantir, start_cell):
    pr_res = palantir.core.run_palantir(ms_data, start_cell, num_waypoints=500, terminal_states=["D2_C_TAGAGCTCATACTACG-0","5 DPI_TACGGTACATCGATGT-1"])
    return (pr_res,)


@app.cell
def _(adata_pseudot, pr_res, sc):
    adata_pseudot.obs["palantir_pseudotime"] = pr_res.pseudotime
    sc.pl.scatter(
        adata_pseudot,
        basis="diffmap",
        color=["palantir_pseudotime"],
        components=[1,2],
        color_map="gnuplot2"
    )

    return


@app.cell
def _(adata_pseudot, sc):
    #sc.tl.tsne(adata_subset)
    sc.pl.scatter(
        adata_pseudot,
        basis="umap",
        color=["palantir_pseudotime"],
        color_map="gnuplot2",
    )
    return


@app.cell
def _(adata_pseudot, sc):
    sc.pl.violin(
        adata_pseudot,
        keys=["dpt_pseudotime", "palantir_pseudotime"],
        groupby="MuSC_state",
        rotation=45,
 
    )
    return


@app.cell
def _(adata_pseudot, plt, sc):
    sc.pl.embedding(
        adata_pseudot,
        basis="umap",
        color=["Pax7", "Cdc20", "Myog", "Mmp14"],
        frameon=False,
        s=80
    )
    plt.show()
    return


@app.cell
def _(adata_pseudot, pr_res):
    adata_pseudot.obsm["palantir_fate_probabilities"] = pr_res.branch_probs
    return


@app.cell
def _(adata_pseudot, palantir, plt):
    masks = palantir.presults.select_branch_cells(adata_pseudot,q=.01, eps=.01)
    palantir.plot.plot_branch_selection(adata_pseudot)
    plt.show()
    return


@app.cell
def _(adata_pseudot, palantir, plt):
    palantir.plot.plot_trajectories(adata_pseudot, pseudotime_interval=(0, .9))
    # When using cell_color="branch_selection" be aware of the overlap between branches:
    palantir.plot.plot_trajectories(adata_pseudot, cell_color = "branch_selection", pseudotime_interval=(0, .9))
    plt.show()
    return


@app.cell
def _(adata_pseudot, palantir):
    gene_trends = palantir.presults.compute_gene_trends(
        adata_pseudot,)
    return (gene_trends,)


@app.cell
def _():
    return


@app.cell
def _(gene_trends, palantir, plt):
    palantir.plot.plot_gene_trend_heatmaps(gene_trends, ["Btg2", "Pax7", "Mmp14", "Cdc20", "Myog", "Cdk1", "Cdkn1c"], 
                                           branch_names = ['Activated MuSCs', 'Commited progenitors'])
    plt.show()
    return


@app.cell
def _(gene_trends, palantir, plt):
    palantir.plot.plot_gene_trends(gene_trends, ["Btg2", "Pax7", "Mmp14", "Cdc20", "Myog", "Cdk1", "Cdkn1c"], 
                                           branch_names = ['Activated MuSCs', 'Commited progenitors'])
    plt.show()
    return


@app.cell
def _(OUTDIR, adata_pseudot, os):
    adata_pseudot.write_h5ad(os.path.join(OUTDIR, "adata_pseudot.h5ad"), compression='gzip')
    return


@app.cell
def _(adata_pseudot, gene_trends, palantir, plt, terminal_cells):
    import math


    def get_plot(adata_pseudot, gene_trends, genes, ncols=3):
        nrows = math.ceil(len(genes) / ncols)
        fig, axes = plt.subplots(nrows, ncols, figsize=(4*ncols, 3*nrows))
        axes = axes.flatten()
        for i, gene in enumerate(genes):
            ax = axes[i]
            palantir.plot.plot_gene_trends(
                gene_trends,
                [gene],
                branch_names=["Activated MuSCs", "Commited progenitors"],
                ax=ax  # plot directly on ax
            )
            ax.set_title(gene)
        # Hide unused subplots
        for ax in axes[len(genes):]:
            ax.set_visible(False)
        plt.tight_layout()
        plt.show()


    get_plot(adata_pseudot, gene_trends, terminal_cells)
    return


@app.cell
def _(gene_trends):
    gene_trends.keys()
    return


if __name__ == "__main__":
    app.run()
