![SpaAnno • spatial transcriptomics • predicted dominant cell types in a synthetic cortex](docs/assets/spaanno.png)

<p align="center"><strong>English</strong> &nbsp;·&nbsp; <a href="README_CN.md">简体中文</a> &nbsp;&nbsp; | &nbsp;&nbsp; <a href="WORKBENCH.md">Workbench</a> &nbsp;·&nbsp; <a href="CLI.md">Command line</a> &nbsp;·&nbsp; <a href="PYTHON.md">Python tutorial</a> &nbsp;·&nbsp; <a href="METHODS.md">Methods</a> &nbsp;·&nbsp; <a href="https://doi.org/10.5281/zenodo.25403710">Data &amp; code</a></p>

# SpaAnno

**Estimate cell-type proportions, predict expression outside a spatial panel, or fill gaps in a map you already have.** SpaAnno runs locally. Use the browser workbench to explore a tissue section or the command line to process a series of samples.

**v1.0.0** &nbsp; / &nbsp; Python 3.11+ &nbsp; / &nbsp; CPU · CUDA · Windows DirectML &nbsp; / &nbsp; [MIT](LICENSE)

## Choose an analysis

| What you have | What you want | Start here |
|:--|:--|:--|
| Spatial counts and a labeled single-cell reference | Cell-type proportions at each spot or grid location | [`spaanno annotate`](CLI.md#annotate) |
| Spatial counts, coordinates, and a labeled reference | Maps of unmeasured genes or local recovery of partially measured genes | [`spaanno enhance`](CLI.md#enhance) |
| An existing map, coordinates, non-target counts, and partial target measurements | Correct the remaining sites without retraining the mapper | [`spaanno refine`](REFINE.md) |

At a tissue boundary, two adjacent spots can have very different expression profiles. SpaAnno tests how well physical neighbors and transcriptionally similar sites predict measured genes, then weights the two graphs at each location. For deconvolution, it estimates how much of the difference between tissue and reference expression comes from cell composition. Annotated sections from other samples can provide additional training data.

## Install

Clone the repository or unpack the source archive. Run the remaining commands in the folder containing `pyproject.toml`. We recommend Python 3.12.

```sh
git clone https://github.com/GaoChuanjun-CompBio/SpaAnno.git
cd SpaAnno
```

**macOS or Linux**

```sh
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install .
spaanno doctor
```

**Windows · Command Prompt**

```bat
py -3.12 -m venv .venv
.venv\Scripts\activate.bat
python -m pip install .
spaanno doctor
```

The CPU is sufficient for all examples. For GPU setup, the tested package versions, and PowerShell commands, see [Installation and devices](SETUP.md).

Prefer to run the analysis one step at a time? Open the [Python walkthrough](PYTHON.md) or the [Jupyter notebook](examples/SpaAnno.ipynb). Both use the data in this repository.

## Explore a section in your browser

```sh
python workbench.py
```

Open the built-in examples, select a cell type or gene, and inspect the map. To use your own data, choose **Import data** and select the folder with your reference and spatial counts. Check the detected count layers, labels, and coordinates before running. Use the language switch at the top right for English.

[![Local workbench showing a synthetic tissue section](docs/assets/home.png)](WORKBENCH.md)

[Workbench guide](WORKBENCH.md) &nbsp;·&nbsp; [Supported formats](workbench/IMPORT_FORMATS.md) &nbsp;·&nbsp; [Compare methods](workbench/OPTIONAL.md)

## Try a map correction

Keep the initial predictions from your mapper. Where measurements are available, SpaAnno calculates the difference between each measurement and its prediction. It weights residuals by distance and expression similarity to correct nearby predictions on the same section.

```sh
spaanno refine --example example_input
spaanno refine --input example_input --out-dir example_result
```

![GeneA in the synthetic example. The three maps share a color scale.](docs/assets/refine.png)

*GeneA has 103 measurements and 258 missing sites. Gray dots mark sites omitted from each view. The second gene has a different measurement pattern.*

Open `example_result/comparison.svg` to inspect the maps. **`completed.csv`** retains the measurements and fills the gaps. **`change.csv`** records the signed change at each predicted site. A measured zero counts as data. Leave missing values blank.

<details>
<summary><strong>Use the same correction in Python</strong></summary>

Run this after generating `example_input`. Use a fresh output folder.

```python
from spaanno_refine import refine_tables

report = refine_tables("example_input", "result_from_python")
print(report["updated_entries"])  # 544 across two genes
```

See [CSV inputs and the NumPy interface](REFINE.md) for `refine_projection`, masks, buffers, and section identifiers.

</details>

## Run the two reference-based analyses

The synthetic example has 216 reference cells, 54 spots, and one gene absent from the spatial panel. The two analyses can run independently.

```sh
python examples/make_demo.py --out-dir demo
spaanno annotate --reference demo/reference.h5ad --query demo/spatial.h5ad --output demo/annotation
spaanno enhance --reference demo/reference.h5ad --query demo/spatial.h5ad --cells-per-spot-key n_cells --output demo/enhanced.h5ad
python examples/check_demo.py --data-dir demo --fractions demo/annotation/fractions.csv --enhanced demo/enhanced.h5ad
```

Read `demo/annotation/fractions.csv` for spot-by-type proportions and `demo/enhanced.h5ad` for spatial expression. Only the final check reads the known synthetic proportions.

## Reproduce and cite

| Resource | Contents |
|:--|:--|
| [Methods](METHODS.md) | Graph weighting, residual correction, and cell-type deconvolution |
| [Examples](examples/) &nbsp;·&nbsp; [Tests](tests/) | Synthetic inputs, output checks, and device diagnostics |
| [Zenodo reproducibility archive](https://doi.org/10.5281/zenodo.25403710) | Source data, figure scripts, benchmark protocols, and software snapshots |
| [Troubleshooting](SETUP.md#troubleshooting) &nbsp;·&nbsp; [Contributing](CONTRIBUTING.md) | Setup help and reproducible issue reports |

For software use, cite **SpaAnno contributors. SpaAnno, version 1.0.0** ([repository](https://github.com/GaoChuanjun-CompBio/SpaAnno), [CITATION.cff](CITATION.cff)). For analyses that use the archived tables or workflows, also cite the [reproducibility archive](https://doi.org/10.5281/zenodo.25403710).

SpaAnno is distributed under the [MIT license](LICENSE). Optional comparators and third-party datasets retain their own licenses and citation requirements.
