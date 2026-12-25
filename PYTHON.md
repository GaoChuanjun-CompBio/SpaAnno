[简体中文](PYTHON_CN.md) · [Home](README.md) · [Jupyter notebook](examples/SpaAnno.ipynb) · [CSV and array interfaces](REFINE.md)

# Map cell types and gene expression in a synthetic tissue

Run the cells in order. The first example combines 216 reference cells with 54 spatial spots. The second corrects a map with partial measurements at 361 sites. All inputs are synthetic. Both examples run on CPU with the files included in the repository.

From the repository root, install `python -m pip install . jupyterlab matplotlib` in a Python 3.12 environment and run `python -m jupyterlab`. Select this environment as the kernel. Restart from this cell to create a fresh output directory.

```python
from pathlib import Path
from tempfile import mkdtemp
import subprocess
import sys

import anndata as ad
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

here = Path.cwd().resolve()
root = next(d for d in (here, *here.parents) if (d / "examples/make_demo.py").is_file())
out = Path(mkdtemp(prefix="spaanno-example-"))

def run(*args):
    result = subprocess.run([sys.executable, *map(str, args)], text=True, capture_output=True)
    if result.returncode:
        raise RuntimeError(result.stderr or result.stdout)

run(root / "examples/make_demo.py", "--out-dir", out)
ref = ad.read_h5ad(out / "reference.h5ad")
st = ad.read_h5ad(out / "spatial.h5ad")
print("Reference:", ref.shape, "Spatial:", st.shape)
print("Only in the reference:", ref.var_names.difference(st.var_names).tolist())
```

```text
Reference: (216, 145) Spatial: (54, 144)
Only in the reference: ['REF_ONLY']
```

## Estimate the cell mixture at each spot

The reference contains cell-type labels. The target contains counts and coordinates. Use the installed command through the current Python interpreter, then match the output rows to the original spot IDs. Each row should sum to one.

```python
run("-m", "spaanno", "annotate",
    "--reference", out / "reference.h5ad", "--query", out / "spatial.h5ad",
    "--backend", "cpu", "--output", out / "annotation")
fractions = pd.read_csv(out / "annotation/fractions.csv", index_col=0).loc[st.obs_names]
assert np.allclose(fractions.sum(axis=1), 1)
print(fractions.head(3).round(3).to_string())
```

```text
Type_A  Type_B  Type_C
spot                            
spot_0_0   0.678   0.235   0.087
spot_1_0   0.683   0.238   0.079
spot_2_0   0.640   0.259   0.102
```

## Predict a gene absent from the spatial panel

`REF_ONLY` was measured in the reference cells. SpaAnno projects it onto the same spots as the cell-type estimates. Plot the corresponding maps on separate scales. One is a fraction, the other is predicted expression per cell.

```python
from spaanno.enhancement.workflow import enhance

prediction = enhance(ref, st, genes=["REF_ONLY"], projection_only=True, backend="cpu")
assert prediction.obs_names.equals(st.obs_names)
assert not prediction.var["used_for_mapping"].any()
a = fractions["Type_A"].to_numpy()
b = np.asarray(prediction.X).ravel()
xy = st.obsm["spatial"]
fig, axes = plt.subplots(1, 2, figsize=(9.3, 3.6), layout="constrained")
for ax, values, title, cmap in zip(
    axes, (a, b), ("Type A  /  fraction", "REF_ONLY  /  expression per cell"),
    ("Blues", "viridis"),
):
    dots = ax.scatter(*xy.T, c=values, cmap=cmap, s=620, marker="h", linewidths=0)
    ax.set(xlim=(-0.7, 8.7), ylim=(-0.7, 5.7), aspect="equal")
    ax.set_title(title, loc="left", fontsize=12, pad=13, color="#17334f")
    ax.axis("off")
    fig.colorbar(dots, ax=ax, shrink=0.73, fraction=0.05)
plt.show()
```

![Cell fractions and predicted expression](docs/assets/python.png)

## Check the estimate against the simulation

The known proportions are used only in this check. Total variation is half the sum of absolute differences across cell types, averaged here across the 54 spots.

```python
truth = pd.read_csv(out / "known_fractions.csv", index_col=0).loc[fractions.index, fractions.columns]
tv = 0.5 * (truth - fractions).abs().sum(axis=1)
print(f"Mean total variation on the example: {tv.mean():.4f}")
```

```text
Mean total variation on the example: 0.0237
```

## Correct predictions from another mapper

Switch to the second example. Its four CSVs provide coordinates, non-target counts, a prediction for each site, and partial measurements of two target genes. Empty fields indicate missing values. A zero is a measurement. The two genes have different sets of measured sites.

```python
from spaanno_refine import refine_tables

folder = root / "examples/refine"
target = out / "corrected"
report = refine_tables(folder, target)
measured = pd.read_csv(folder / "observed.csv", index_col=0)
completed = pd.read_csv(target / "completed.csv", index_col=0).loc[measured.index, measured.columns]
seen = measured.notna().to_numpy()
assert np.isfinite(completed.to_numpy()).all()
assert np.allclose(completed.to_numpy()[seen], measured.to_numpy()[seen])
print("Measured:", report["measured_entries"], "Updated:", report["updated_entries"])
print(completed.head(3).round(3).to_string())
```

```text
Measured: 178 Updated: 544
       GeneA  GeneB
site               
s0000  2.000  1.000
s0001  2.473  1.052
s0002  2.000  1.134
```

## Read the output

Open `out / "corrected" / "comparison.svg"` to compare predictions on the same color scale. The completed table combines predictions and measurements. The `change.csv` file records each signed update. To find the temporary folder, evaluate `str(out)`. Copy the results you want to keep to a permanent location.

Try a new map by replacing `folder` with the directory containing your four CSVs. Keep the same linear units for predictions and measurements and supply a new output path.
