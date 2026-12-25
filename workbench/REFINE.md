# Correct an existing spatial expression prediction

[中文](REFINE_CN.md) · [Example files](examples/refine/)

Use this CPU command when a target gene was measured at some sites and you have predictions for **all** sites, for example from a reference mapper. At measured sites SpaAnno subtracts the prediction from the measurement. It uses nearby residuals to adjust predictions at missing sites. It does not train a mapper. If a gene was never measured on a section, use a whole-gene prediction method instead.

## Try the example

In an environment in which this distribution is installed, choose new directory names for each run.

```sh
spaanno refine --example example_input
spaanno refine --input example_input --out-dir example_result
```

The same command is available as `spaanno-refine` and `python -m spaanno_refine`. The example has 361 sites and two genes with different masks. It preserves 178 measurements and predicts 544 missing entries. View `comparison.svg` in a browser.

**Local workbench.** Start the optional local server, select **Refine maps**, then choose the example or the four CSVs below. Select the gene and section to compare predictions on the same sites and color scale, or inspect the signed changes. A results download excludes input matrices. A replay download includes them. The example-only HTML preview does not run analyses. Use the command line if the browser request would exceed 64 MiB.

## Prepare the four files

Use UTF-8 CSV. The first column in every file is `site`. Give each site one unique string ID across all sections. The interface aligns rows by name and writes them in coordinate order. Gene names must match exactly. Avoid empty or duplicate names, including case variants.

| File | Other columns |
| --- | --- |
| `coords.csv` | `x,y`, optional `section` and `role`. Coordinates must be unique within section and use equal physical units on both axes. Default section is 1. Use `role=use` or `role=buffer`. |
| `counts.csv` | Nonnegative counts for at least one measured, non-target gene. These values determine expression similarity. |
| `projection.csv` | Fixed nonnegative predictions for each target gene at every site, including measured sites. |
| `observed.csv` | Target measurements. Leave unmeasured entries empty or use `NA`. Zero is a real measurement. |
| **Alternative fourth file** `mask.csv` | Replace `observed.csv` with this file and include target columns in `counts.csv`. For each target, 1 uses its measurement and 0 requests a prediction. The routine removes all target columns before computing similarities. |

Use the same **linear scale and units** for target measurements and predictions. For per-cell predictions, first convert target measurements to per-cell units. Use `observed.csv` if non-target counts and target measurements have different units. Do not fill in missing targets with zero. On buffer rows, leave all targets unmeasured or set all masks to zero. These rows inform section geometry only and receive no predictions.

A section needs at least three measured sites for each target being corrected. Targets sharing a measurement mask in one section are processed jointly. Their visible residuals determine a pooled slope that also contributes to each gene's slope. Consequently, correcting one gene at a time can differ from correcting a panel. For a masking experiment, obtain the initial predictions without the held measurements and exclude target genes from the fitting features. The interface cannot inspect how an external projection was fitted.

## Python

```python
from spaanno_refine import refine_tables, refine_projection

report = refine_tables("example_input", "result_from_python")
print(report["updated_entries"])
```

For one section and one shared mask, the following example has two target genes, four measured sites, one prediction site and one buffer site.

```python
import numpy as np
from spaanno_refine import refine_projection

fit = np.array([[5,1],[4,1],[4,2],[2,4],[1,5],[2,3]])
xy = np.array([[0,0],[1,0],[2,0],[0,1],[1,1],[2,1]])
projection = np.array([[1,2],[1,2],[1,1],[2,1],[2,1],[2,1]], float)
visible = [0, 1, 3, 4]
measured = np.array([[0,3],[1,2],[3,0],[2,1]], float)
held = [2]
updated = refine_projection(fit, xy, projection, visible, measured, held)
assert updated.shape == (1, 2)
```

Array rows are sites and columns are genes. Use zero-based indices. Supply only measured rows, in `visible` order, and include every site's coordinates. The array API returns held rows in `held` order. Indices in neither list are buffers.

## Files written

- `updated.csv` contains predictions for missing entries only. `completed.csv` retains measured values and fills the missing ones. Buffer entries stay blank.
- `change.csv` is the updated prediction minus the original prediction at each missing entry. It measures a change, not accuracy.
- `comparison.svg` shows one gene and section with missing values. `report.json` lists groups, versions, counts and SHA-256 checksums.

This performs the single direct correction used with fixed external projections. The separate `enhance` workflow also fits expression trends and can apply regional correction.
