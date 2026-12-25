# Command-line guide

[Home](README.md) · [简体中文](CLI_CN.md) · [Installation](README.md) · [Methods](METHODS.md)

Run from a shell with SpaAnno installed. Use new output paths. For the GUI's folder import and automatic input checks, see the [workbench guide](GUIDE_EN.md).

## Prepare AnnData files

| Field | Reference | Spatial query |
|---|---|---|
| Rows | Individual cells | Spots, grids, or segmented cells |
| Columns | Unique gene IDs in `var_names` | Compatible gene identifiers from the same species |
| Counts | Raw nonnegative integer RNA counts | Raw counts for deconvolution. For reconstruction, use one of the scale options below. |
| Labels | `obs["cell_type"]` | No cell-type labels required |
| Coordinates | Needed for annotated training sections | `obsm["spatial"]` with two columns. Optional for deconvolution with reference labels alone. |
| Section ID | Required for annotated training sections | Use `obs["section"]` for multiple sections. Add `--section-key section` to `enhance`. |

Keep unique, nonempty row names. For `annotate` the default count layer is `counts`. If counts are stored in `X`, specify `--reference-layer X --query-layer X` as appropriate. The `enhance` command looks for `layers["counts"]` first and otherwise uses `X`. Do not supply log-normalized expression, staining, or pathology annotations as raw counts.

Use physical coordinates in the same units on both axes, unique within each section. For a staggered Visium array, use physical or undistorted image coordinates. Correct gene identifiers before fitting. Deconvolution with reference labels alone normalizes case. Reconstruction and annotated-section training use exact identifiers.

## Annotate

Estimate cell-type proportions from a reference with cell labels.

```sh
spaanno annotate --reference reference.h5ad --query query.h5ad --output results_annotation
```

Use `--label-key` for a different label column. The optional query coordinates support local smoothing within sections. To assess the fitted composition, inspect these three outputs.

| Output | Interpretation |
|---|---|
| `fractions.csv` | Cell-type fractions at each location. Each row sums to one. |
| `annotations.csv` | Dominant type and its fraction. This fraction describes a mixture. |
| `run.json` | Reference matching, calibration, and runtime information. |

### With annotated spatial training sections

```sh
spaanno annotate --reference training_cells.h5ad --query heldout_grids.h5ad --spatial-donors --grid-width 100 --output results_transfer
```

Supply labeled cells from at least two training samples distinct from the target. The reference needs `donor`, `section`, and `cell_type` columns plus physical `obsm["spatial"]`. The query must contain counts aggregated at the same grid width with section IDs and **integer grid indices** in `obsm["spatial"]`. The value 100 uses the reference coordinate units. A reference component and models trained on shifted grids contribute to the final fractions.

## Enhance

Choose **one** scale for each run. Set `--cell-type-key` if the reference label column has a different name.

| Spatial input | Option |
|---|---|
| Multicellular locations with positive measured cell counts | `--cells-per-spot-key n_cells` |
| Segmented cells or linear expression already expressed per cell | `--per-cell` |
| Reference projection without local recovery | `--projection-only` |

```sh
spaanno enhance --reference reference.h5ad --query query.h5ad --cells-per-spot-key n_cells --output enhanced.h5ad
spaanno enhance --reference reference.h5ad --query mean_per_cell.h5ad --per-cell --output enhanced_per_cell.h5ad
spaanno enhance --reference reference.h5ad --query query.h5ad --projection-only --output projected.h5ad
```

A gene absent from the spatial panel uses reference projection. For a partially measured target, the workflow can use residuals at other locations on the same section. A count of zero is a measurement.

### Hold out measured targets

```sh
spaanno enhance --reference reference.h5ad --query query.h5ad --cells-per-spot-key n_cells --section-key section --fold-key fold --genes SPP1 CD68 --output masked.h5ad
```

Here `section` and `fold` name columns in the query's `obs` table. The targets must occur in the reference. Exclude target genes from `--fit-genes`. The default fit uses up to 12 reference cells per type and requests up to 256 highly variable genes. An unrestricted run may also report fitting genes. Use held-out genes for evaluation.

For a buffered block, assign the block and its surrounding buffer to the same test fold. Score the block interior only. See [the synthetic check](examples/check_regional.py).

## Refine

Use a fixed expression map with measurements at a subset of sites. This command reads CSV files and runs on CPU.

```sh
spaanno refine --example example_input
spaanno refine --input example_input --out-dir example_result
```

[Prepare the four input files or use the Python API](REFINE.md).

## Check the environment

```sh
spaanno --version
spaanno doctor
spaanno annotate --help
spaanno enhance --help
spaanno refine --help
python -m unittest discover -s tests -v
```

From a source checkout, run `python examples/check_device.py cpu report_cpu.json` with a CPU environment. Substitute `cuda` or `directml` for a system configured for that device. Record the detected backend for reproducibility. See [installation notes](README.md).
