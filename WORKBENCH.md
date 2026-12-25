# The local workbench

[Overview](README.md) · [简体中文](WORKBENCH_CN.md) · [Import formats](workbench/IMPORT_FORMATS.md) · [Optional methods](workbench/OPTIONAL.md)

Open a synthetic tissue, switch between cell types or genes, and explore the maps before preparing your own files.

## Start the workbench

After [installing SpaAnno](SETUP.md), run this command from the repository root.

```sh
python workbench.py
```

The browser opens a local session at `127.0.0.1`. Use the upper-right language switch for English. Keep the terminal open and press Ctrl+C there to stop. For a different results folder, use `python workbench.py --workdir my_runs`. The default is `~/SpaAnno/runs`.

![Cell composition in a synthetic tissue section](docs/assets/home.png)

## Work with your data

1. **Choose the question.** Start with cell-type deconvolution, whole-gene prediction, or local recovery. If you already have a map, choose **Refine maps**.
2. **Select a folder or archive.** The importer recognizes AnnData, 10x H5 and MTX, delimited tables, and supported segmented Xenium data. Select a labeled reference for the two reference-based analyses. FASTQ, BAM, or unsegmented images need upstream processing.
3. **Check the preview.** Confirm the species, tissue, gene identifiers, count layer, coordinate units, and
   reference labels. Inspect retained locations and shared genes. Use advanced controls to change the mapping or filtering.
4. **Inspect the results.** Select the gene or cell type and compare maps on shared locations. For an optional method, inspect its coverage and actual device before comparing. A map alone cannot establish accuracy.
5. **Export.** Save the tables, settings, citations, and logs. A replay archive can include molecular data and identifiers. Keep it private unless the source terms permit redistribution.

## Correct a prediction from another mapper

![Direct correction on synthetic data](docs/assets/correction.png)

Choose **Refine maps**, then load the example or supply coordinates, non-target gene counts, initial predictions, and partial measurements. [The input guide](REFINE.md) covers gene and site matching, missing values, and units.

## Make a standalone copy

For repeated use with optional external packages, create a permanent workbench directory. The export includes the same computational modules as the repository. It uses your active Python environment.

```sh
python workbench.py --export local/SpaAnno
cd local/SpaAnno
python server.py
```

Run standalone tools such as `replay.py` and `install_sources.py` from this directory. For input checks and comparison environments see the [user guide](workbench/GUIDE_EN.md), [import validation](workbench/IMPORT_CHECKS.md), and [optional method guide](workbench/OPTIONAL.md).

## Optional comparators

For a Git checkout, place the optional SpaGE folder at `optional/SpaGE/` under the repository root. Keep its license and README. From the repository root, use `python workbench/install_sources.py METHOD archive.zip` for the separately downloaded source archives listed in the [optional method guide](workbench/OPTIONAL.md). Both the installer and launcher use `optional/sources/` by default and honor `SPAANNO_SOURCES`. Restart the server after installation. The base analyses and all built-in examples work without these downloads.
