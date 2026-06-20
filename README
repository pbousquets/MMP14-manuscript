# Mmp14 Satellite Cell Analysis

Analysis and preprocessing code for _Mmp14 loss in satellite cells alters daughter doublet cell symmetry through ECM niche remodelling_.

The notebooks in this repository are saved as plain Python files, but they were authored and run in [marimo](https://marimo.io/). For the best experience, open and execute them with marimo rather than as standard scripts.

## What is here

- `collate_data.py`: downloads, loads, and merges GEO-derived datasets into AnnData objects, then saves a combined atlas input file.
- `analysis.py`: performs quality control, doublet detection, normalization, scVI integration, clustering, and UMAP-based visualization.
- `requirements.txt`: environment specification used for the analysis workflow.

## Workflow

It's easy:

1. Run `collate_data.py` to assemble the merged AnnData object.
2. Run `analysis.py` to perform QC, integration, clustering, and plotting.

## Notes before running

- Several paths in the code are absolute and point to the original analysis environment (they were left as originally run). Update them before executing the code.
- The scripts expect a Python environment with single-cell analysis libraries such as `scanpy`, `anndata`, `scvi-tools`, `seaborn`, `matplotlib`, and `marimo`.
- Because the files were written as marimo apps, interactive execution is recommended when exploring the pipeline.

## Outputs

The analysis pipeline writes annotated AnnData files such as:

- `annotated_data.h5ad`
- `annotated_data_with_integration_300.h5ad`
- `merged_muscle_regeneration_atlas_new.h5ad`

These files are saved to the output directory configured inside the scripts.

## Reproducibility

If you want to reproduce the original environment, start from `requirements.txt` and install the packages into a fresh environment before running the marimo apps.
