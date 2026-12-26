# SpaAnno

SpaAnno estimates cell-type proportions and reconstructs gene expression across tissue sections from spatial counts and labeled reference cells. A separate CPU command corrects an existing map with measurements of the target gene at a subset of sites.

- `spaanno annotate` estimates cell-type proportions.
- `spaanno enhance` predicts unmeasured genes and recovers local expression.
- `spaanno refine` corrects existing predictions without retraining a mapper.
- `spaanno doctor` reports the available devices.

## Try the bundled example

```sh
spaanno refine --example example_input
spaanno refine --input example_input --out-dir example_result
```

Open `example_result/comparison.svg` to see the maps. The full source repository includes a local browser workbench, examples and tests.

[Documentation and source](https://github.com/GaoChuanjun-CompBio/SpaAnno) · [Reproducibility archive](https://doi.org/10.5281/zenodo.25645708)
