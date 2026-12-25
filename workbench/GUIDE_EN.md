# SpaAnno local workbench

[Refine an existing map](REFINE.md) · With target-gene measurements at a subset of sites, use `spaanno refine` or **Refine maps** in the local workbench to correct predictions from other mappers.

[English README](README.md) · [中文首页](README_CN.md) · [Import formats](IMPORT_FORMATS.md) · [Methods](METHODS.md) · [Optional controls](OPTIONAL.md) · [Import checks](IMPORT_CHECKS.md)

SpaAnno estimates cell-type fractions and reconstructs spatial gene expression. These are separate tasks. Computation runs on the local computer. Deconvolution and reconstruction use a labeled reference. Map correction accepts an existing prediction instead. The program starts with count matrices. Process sequencing reads, images and unsegmented transcripts with the appropriate platform software first.

## Install or run

For a repository checkout, start `python workbench.py` from the top level. The following steps apply to a standalone workbench. Unpack `SpaAnno_Local.zip` and work in the directory containing `server.py`. Use 64-bit Python 3.12. The initial installation may need internet access.

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install .
.\.venv\Scripts\python.exe -B server.py
```

On Windows you may subsequently use `start.cmd`. On Linux or macOS, create the environment with `python3.12 -m venv .venv` and replace the executable above with `.venv/bin/python`. The GUI has been tested on Windows. For compatible Windows GPUs, `pip install ".[directml]"` installs the optional backend in the active environment. A compatible CUDA build of PyTorch is required for CUDA. The automatic setting checks CUDA, DirectML and CPU in that order. Check the actual device in each run. Controls use separate CPU processes.

Keep the terminal open. Use the top-right language switch for English. Exit with Ctrl+C in the terminal. The separate HTML preview shows precomputed synthetic examples and cannot import data or start computation.

## Run a sample

1. Leave **Cell-type annotation** and **SpaAnno** selected. Choose **Import data** and select one folder, an archive, or multiple files. Start with `demo/inputs.zip`. A separate training example is in `demo/sections/inputs.zip` and uses bin width 4. Do not select the entire demo folder.
2. Confirm the reference on the left and the query on the right. Add separate directories with **+ Folder** or supplementary files with **+ Files**. Select one target matrix at a time. A joint matrix can contain multiple sections. When only a new query is available, the reference list also offers post-QC counts from up to 100 recently completed, non-demo runs. Check tissue, species, gene coverage and retained labels before reusing a reference.
3. Use the validation-only action to inspect the QC report, time estimate, methods and device. The combined validation and analysis action proceeds automatically for a clear single-method input. Warnings, optional controls and automatically suggested targets require confirmation. Use the back button to edit settings.
4. Inspect one section and cell type or gene at a time. Compare only methods for that task, using the same positions and scale. Without ground truth, the display does not rank methods. Export a CSV, image or complete results archive.

## Inputs and units

| Task | What to provide |
|---|---|
| Cell labels only | Reference counts with cell types, target counts and optionally positions. Without positions the spatial step and map are skipped. At least two valid types with at least eight informative cells each are required. |
| With labeled sections | Annotated cells with coordinates, section and donor IDs from at least two independent training samples. Allow at least 25 informative reference cells per eligible type. Use target grid indices or bin segmented target cells at the same physical width. Do not share donors across training and query. |
| Local recovery | Coordinates and nonnegative raw totals with measured cells per spot, or explicitly selected per-cell mean expression. Preserve measured zero values. Neighboring visible measurements contribute. |
| Whole-gene prediction | Reference counts including target genes and spatial counts with positions. The spatial fitting panel excludes all specified targets. Predictions use reference projection even if measured columns exist. |

A blank target field in the folder workflow suggests up to four shared genes that vary across reference cell types. Review the list or enter names explicitly for a planned analysis. Reference-only genes must be requested explicitly. Local comparisons require measured targets.

## Recognized formats

- **AnnData**. Prefer raw counts, commonly `layers["counts"]`. The importer also checks common count layer names and `X`. If an invalid count scale in `X` prompts a fallback to `raw.X`, confirm that the latter actually contains counts. Integer validation alone cannot establish measurement history. A unique gene-symbol or ID field can be proposed when it at least doubles overlap and provides at least two matches. To force the original variable index, enter `index` for the gene column.
- **Visium**. Select `filtered_feature_bc_matrix.h5` with the corresponding `spatial` directory or `spatial.tar.gz`. A sparse triplet with `matrix.mtx.gz`, `features.tsv.gz` (or `genes.tsv.gz`) and `barcodes.tsv.gz` also works. Prefixes must match. The reader retains the Gene Expression channel and aligns tissue barcodes to the native position table. Only in-tissue spots are used. Raw unfiltered spatial barcode matrices require the tissue flag. Standard position files usually do not provide cell counts. Never invent these for local recovery.
- **Segmented cells**. Select `cell_feature_matrix.h5` with `cells.csv.gz` or a compatible centroid table. Confirm square bin width in the same units as x and y. The importer sums counts and records cell numbers per section and bin using zero-based floor division. Do not bin a spot matrix again.
- **UTF-8 CSV or TSV**. Use a header and unique IDs in the first column. For a transposed counts table, put gene names first and cell IDs across columns. The reader checks metadata identifiers for orientation. Keep labels and coordinates in separate tables. Identifiers and barcode suffixes must agree. For Parquet metadata install `pyarrow` in the same interpreter.
- **RDS**. Only open trusted R objects. Install R with `Rscript`, Matrix and the object-specific packages. Choose the original counts assay for a Seurat object. Multiple split layers require explicit preparation. Counts in a gene-by-cell matrix, SingleCellExperiment, SpatialExperiment and compatible SummarizedExperiment objects can also be read. Missing labels and coordinates can be supplied separately.
- **Archives**. ZIP, TAR, TAR.GZ, TGZ and gzipped individual files are accepted within size and entry limits. Select only relevant folders. The application limits each selection to 4,096 entries and 32 GiB of admitted input, with separate extraction bounds. Available RAM and disk space may impose tighter limits.

## Review and reproduce

Advanced fields override inferred layers, matrix orientation, species, barcode keys, cell type, section, donor, number of cells, coordinate columns and grid settings. Enable filtering only when appropriate. Default minimum counts and features are zero. The mitochondrial cap is 100%. The default removes empty rows and, in annotation, spots without usable shared signal. It does not turn missing values into measured zeros. Unlabeled reference cells require explicit exclusion. If case-insensitive matching increases overlap sharply, verify species before continuing. The software cannot validate tissue identity or infer orthologs by matching names.

The complete archive includes processed model inputs, `preprocessing.json`, settings, logs, method citations and outcomes. A binned run includes `grid_membership.csv` for cells surviving row QC. Keep the original downloads separately. To replay a trusted, extracted run from the processed inputs, execute `python -B replay.py "path_to_results"` in the workbench environment. Use the same software and backend when testing numerical agreement.

Runs are stored in `~/SpaAnno/runs` by default. Protect the full results archives, which can include identifiers, relative source names, coordinates, labels and expression data. Do not publish them without checking permissions. The local browser address contains session access information. Never expose it or forward the server port.
