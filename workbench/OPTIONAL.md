# Optional Controls and Replay Environments

**Git checkout.** If you run `python workbench.py`, use `optional/SpaGE/` in the repository root for the optional SpaGE package. For the source archives listed below, run `python workbench/install_sources.py METHOD archive.zip` there. The instructions below assume the standalone `SpaAnno_Local.zip` layout.

*[中文扩展说明 (OPTIONAL_CN.md)](OPTIONAL_CN.md) · [README](README.md) · [Detailed Guide (GUIDE_EN.md)](GUIDE_EN.md)*

The base SpaAnno workbench runs standalone with built-in lightweight baselines and requires no third-party installations. The workbench never automatically downloads, updates, or re-licenses external projects. Each optional comparator executes in a separate local CPU process (the hardware accelerator selector applies to SpaAnno only). Restart the local server after configuring new environments.

## Optional Import Dependencies

- **Parquet coordinates**: Install `pyarrow` in the workbench environment (`python -m pip install pyarrow`).
- **Trusted R / Seurat `.rds` files**: Install R locally so `Rscript` is on `PATH`, along with `Matrix` plus `SeuratObject`/`Seurat` (for Seurat objects) or `SingleCellExperiment`/`SpatialExperiment`/`SummarizedExperiment` as appropriate. Always supply the raw counts assay (`RNA`, `Spatial`, etc.; not `SCT` or `integrated`). No R installation is needed for AnnData, 10x H5, MTX, or CSV/TSV files.

## Task-Matched Built-In and Optional Comparators

| Task | Built-In Local Baselines | Separately Installed Optional Controls |
|---|---|---|
| Cell-type deconvolution (reference labels) | NNLS, Ridge, KNN15 | Cell2location, DestVI, Tangram, STdGCN, Seurat, RCTD, dtangle |
| Cell-type deconvolution (annotated sections) | Grid Ridge, Grid kNN, Grid ExtraTrees | None |
| Local expression recovery | Spatial kNN, Expression kNN, Fixed Ridge, Tuned Ridge | None |
| Whole-gene prediction | SpaAnno standalone | SpaGE, SpaGE + SPRITE, ENVI, SpaIM, Seurat, Tangram |

Unavailable or version-mismatched controls list exact missing prerequisites in the UI. Individual control failures log errors in `comparison_status.json` without substituting another algorithm.

## Configuring Separate Python and R Environments

- Set `SPAANNO_METHODS` to the full path of a Python executable hosting `tangram-sc` (1.0.4), `cell2location` (0.1.5), `scvi-tools` (1.4.0.post1), `pyro-ppl` (1.9.1), and numerical dependencies (`numpy`, `scipy`, `anndata`, `h5py`, `pandas`, `scikit-learn`).
- Set `SPAANNO_ENVI` to a separate Python executable hosting JAX CPU and ENVI. See [tested_packages.json](tested_packages.json) for observed Windows versions (inventory only, not a cross-platform lock).
- Install R with `Matrix`, `jsonlite`, and desired packages (`Seurat` 5.4.0, `spacexr` 2.2.1, `dtangle` 2.0.10); set `R_LIBS_USER` if using a custom library directory.
- For standalone SpaGE, unpack `SpaGE_Optional.zip` beside `SpaAnno/` so `optional/SpaGE/main.py` and `SpaAnno/server.py` share the same parent folder (retaining its `LICENSE` and `README.txt`).

## Verified Third-Party Source Archives

| Method | Upstream Archive Version | Install Key | Workbench Adaptation |
|---|---|---|---|
| STdGCN | [Yawei Li & Luo Lab, Zenodo 12775443](https://zenodo.org/records/12775443), `luoyuanlab/stdgcn-v1.0.0.zip` (CC BY 4.0) | `STdGCN` | CPU execution, sparse graph, streaming pseudo-spots, progress logging |
| SpaIM | [Bo Li, Zenodo 16684835](https://zenodo.org/records/16684835), `SpaIM_Code.zip` (CC BY 4.0) | `SpaIM` | CPU training adaptation, retaining native and reference-mean-scaled estimates |
| ENVI | [dpeerlab/ENVI `138464fa177f`](https://codeload.github.com/dpeerlab/ENVI/zip/138464fa177f) (MIT) | `ENVI` | Per-section execution with 16,000-step progress reporting |
| SpaGE + SPRITE | [sunericd/SPRITE `af5375a37d2d`](https://codeload.github.com/sunericd/SPRITE/zip/af5375a37d2d) (MIT) | `SPRITE` | Shared panel alignment, skipping unused Squidpy graph dependencies |

After downloading the matching upstream archive manually, register it locally (verifying SHA-256 digests against [verified_sources.json](verified_sources.json) without overwriting existing installs; override target folder via `SPAANNO_SOURCES`):

```powershell
python install_sources.py STdGCN "stdgcn-v1.0.0.zip"
python install_sources.py SpaIM "SpaIM_Code.zip"
python install_sources.py ENVI "ENVI.zip"
python install_sources.py SPRITE "SPRITE.zip"
```

## Outputs, Limits, and Replay

Inspect `timing.json`, `methods.json`, `citations.txt`, `provenance.json`, and `comparison_status.json` in exported archives. Side-by-side displays enforce matching spot IDs, coordinates, sections, targets, units, and (for local recovery) fold IDs; shared visual scales do not establish biological accuracy. All bundled UI demos use synthetic data for workflow verification only. Replay any trusted unpacked export via `python -B replay.py "unpacked_folder"` in the matching software environment.
