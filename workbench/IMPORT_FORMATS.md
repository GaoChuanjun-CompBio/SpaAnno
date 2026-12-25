# Data Import and Automatic Preprocessing

*[中文格式说明 (IMPORT_FORMATS_CN.md)](IMPORT_FORMATS_CN.md) · [README](README.md) · [Detailed Guide (GUIDE_EN.md)](GUIDE_EN.md)*

## Preparing Input Folders

Each run takes one labeled reference matrix and one spatial matrix (a spatial matrix may contain multiple sections distinguished by a section column). Select either one shared parent folder or separate folders/files. Standard platform layouts recognized automatically include:

```text
Visium/
  reference.h5ad
  filtered_feature_bc_matrix.h5
  spatial.tar.gz

GEO/
  reference.h5ad
  GSM0000001_matrix.mtx.gz
  GSM0000001_features.tsv.gz
  GSM0000001_barcodes.tsv.gz
  GSM0000001_tissue_positions_list.csv.gz

Xenium/
  reference.h5ad
  cell_feature_matrix.h5
  cells.csv.gz
```

`.zip`, `.tar`, `.tar.gz`, `.tgz`, and `.gz` files are supported (staging cap: 4,096 entries and 32 GiB). Avoid selecting an entire Downloads or system root directory. Keep evaluation ground truth or prior predictions outside the selected input folder.

| Format | Automatic Recognition | When Confirmation Is Needed |
|---|---|---|
| AnnData `.h5ad` | Row/column IDs, count layers, labels, and coordinates (including legacy structures) | Confirm raw count layer; optionally specify a `var` gene-symbol column |
| 10x `.h5` / `.hdf5` | Standard v3 `matrix` group (Gene Expression channel transposed to cells/spots × genes) | Select manually if multiple slices exist; unfiltered spatial matrices require `in_tissue` |
| Matrix Market `.mtx` | Same-prefix `features.tsv`/`genes.tsv` and `barcodes.tsv` (gzip supported) | Resolve ambiguous gene tables or dimension mismatches |
| UTF-8 `.csv`, `.tsv`, `.txt` | Unique first-column IDs and header row; detects transposed gene × cell tables | Override orientation manually if ambiguous; store metadata in separate tables |
| `.rds` | Trusted files only; read in an isolated local R process | Select raw counts assay / single counts layer (see [OPTIONAL.md](OPTIONAL.md) for R packages) |
| Positions & metadata | CSV, TSV, headerless 10x positions, Parquet (`pyarrow` required) | Align by ID; coordinates must be unique within each section |

Previously processed references from up to 100 recent non-demo runs can also be selected from the reference dropdown (reusing post-QC counts and fields; re-import raw files to relax prior filters).

## Automated Preflight Pipeline

1. **Structural check & alignment**: Validate matrix format and reorder auxiliary tables by ID (preserving `-1` barcode suffixes); block duplicate IDs, non-finite values, or colliding within-section coordinates.
2. **Count layer detection**: Prefer named raw count layers (`counts`, `raw_counts`); otherwise check `X` and prompt confirmation if falling back to `raw.X`.
3. **Gene alignment**: On 10x files, choose the gene-name vs. gene-ID column maximizing overlap; on H5AD, propose a unique `var` gene column when it at least doubles overlap ($\ge 2$ matches; enter `index` to force `var_names`). No cross-species ortholog inference is performed.
4. **Species check**: Check Ensembl IDs or explicit species settings; halt on known conflicts and prompt verification whenever case-insensitive matching yields $\ge 20$ shared genes while exact matching recovers $< 45\%$ of them.
5. **Tissue filter & row QC**: Retain `in_tissue = 1` on 10x position tables and compute total counts, detected genes, and mitochondrial fractions (`MT-` / `mt-`) on working copies without altering source files.
6. **Optional grid binning & preflight pause**: Aggregate segmented single cells on `(0, 0)`-anchored square grids when requested (`grid_membership.csv` exported), verify panel overlap and method dependencies, and pause for review whenever filtering, binning, target suggestion, or warnings occur.

## Configurable QC Defaults

| Setting | Default | Effect |
|---|---|---|
| Exclude zero-count rows | On | Removes rows with zero total signal (individual zero gene counts remain valid) |
| Exclude unlabeled reference cells | Off | Requires all reference cells to carry labels unless explicitly enabled |
| Min total counts / min detected genes | 0 | Removes rows below threshold (spatial total-count cap skipped in `percell` mode) |
| Max mitochondrial fraction | 100% | Uses `MT-`/`mt-` prefix genes (skipped in `percell` mode) |
| Min reference cells per gene | 0 | Filters reference genes only |
| Single-cell grid binning | Off (suggested for segmented inputs) | Sums counts per square grid per section and records cell counts ($\ge 2$ grids required) |
| Min cells per grid | 1 | Applied after binning (units match input coordinates; never re-bin spot matrices) |

## Mode Requirements

| Task | Mode | Required Inputs |
|---|---|---|
| Cell-type annotation | Reference labels (`reference`) | Labeled reference raw counts + target raw counts; optional coordinates |
| Cell-type annotation | Annotated sections (`transfer`) | $\ge 2$ independent training donors with `donor`, `section`, `cell_type`, physical `x, y` + target integer grid indices (`section`, `x, y`) |
| Expression recovery | Spot totals (`counts`) | Target raw counts, coordinates, and positive integer `n_cells` per spot |
| Expression recovery | Per-cell means (`percell`) | Pre-normalized per-cell target expression and coordinates |
| Whole-gene prediction | Projection (`projection`) | Target raw counts and coordinates (no `n_cells` or residual step needed) |

Reference matrices must always contain nonnegative integer raw counts (never log-transformed or scaled values). Specify multi-section IDs via `obs["section"]`. Target genes specified for `enhance` are strictly removed from fitting features; measured zeros remain valid observations whereas absent columns receive whole-gene projection.

## Standard H5AD and CSV Layouts

- **H5AD**: `obs_names`, `var_names`, `layers["counts"]` (or `X`), `obs["cell_type"]`, `obsm["spatial"]` (two columns `x, y`), and optional `obs["section"]`, `obs["n_cells"]`, `obs["donor"]`.
- **CSV / TSV**: UTF-8 comma- or tab-delimited tables with header and unique first-column IDs (`cell_id` / `spot_id`), storing expression counts in one table and labels (`cell_id,cell_type`) or coordinates (`spot_id,x,y,section,n_cells`) in companion tables aligned by exact ID.
