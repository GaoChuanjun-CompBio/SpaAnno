# Folder Import and Software Ingestion Checks

*[中文验收记录 (IMPORT_CHECKS_CN.md)](IMPORT_CHECKS_CN.md) · [README](README.md)*

2026-12-19 · Windows x64 · Python 3.12

## End-to-End Real-Data Ingestion Checks

Seven real spatial inputs from six dataset groups completed nine end-to-end CPU runs (two lymph node sections come from one study; inputs evaluated on multiple tasks are listed separately). These checks verify file ingestion, quality control, alignment, and inference completion only—they do not represent accuracy rankings or independent biological validation. Real datasets and their predictions are not redistributed inside the software bundle.

| Dataset | Input Format | Task | Reference Cells | Spatial Rows | Output Spots / Grids | Types or Genes |
|---|---|---|---:|---:|---:|---:|
| 10x IDC breast cancer | 10x H5 + `spatial.tar.gz` | Annotation | 19,311 | 4,727 | 4,727 | 9 |
| GSE245110 mouse lymph node 1 | MTX + TSV.GZ + positions | Annotation | 13,964 | 4,992 | 885 | 22 |
| GSE245110 mouse lymph node 2 | MTX + TSV.GZ + positions | Annotation | 13,964 | 657 | 657 | 22 |
| Adult mouse anterior brain | H5AD `counts` layer | Annotation | 14,249 | 2,695 | 2,695 | 22 |
| Spotiphy mouse brain | Seurat Spatial RDS | Annotation | 7,175 | 3,476 | 3,476 | 10 |
| Lohoff mouse embryo | Paired H5AD | Annotation | 34,342 | 1,462 | 1,462 | 24 |
| Lohoff mouse embryo | Paired H5AD | Whole-gene prediction | 34,342 | 1,462 | 1,462 | 4 |
| GSE334656 mouse kidney | Xenium H5 + cell table + legacy H5AD | Grid annotation | 1,833 | 155,086 | 2,185 | 10 |
| GSE334656 mouse kidney | Xenium H5 + cell table + legacy H5AD | Local recovery | 1,833 | 155,086 | 2,185 | 4 |

- Each run executed real CPU inference and verified output ID uniqueness, row counts, coordinate counts, finiteness, non-negativity, and unit row sums for composition outputs, re-reading source files against standardized runtime matrices.
- Both mouse lymph node slices matched independent prepared inputs element-for-element across all 15,604 shared genes (885 in-tissue barcodes retained on slice 1).
- Mouse kidney used a same-species kidney reference (`raw.X` confirmed on the legacy AnnData), excluding 16 zero-count gene-channel cells and binning 155,070 cells at width 100 into 2,185 verified grids. Cross-species mismatch detection prompts manual verification before fitting.
- Seurat RDS reading used local R and Seurat with mouse species verified prior to case confirmation. All checks start from count matrices or structured objects (not raw FASTQ files).

## Automated Synthetic Tests and Example Replay

```shell
python -B -m unittest discover -s tests -v
```

- All 29 bundled synthetic import tests pass with `pyarrow` installed (1 Parquet test skipped without `pyarrow`).
- Importing the four bundled synthetic example archives (`annotate`, `transfer`, `enhance`, `whole`) and re-running under the same CPU configuration reproduced reference outputs with **0 maximum absolute difference** and identical row/column axes.
- Browser UI checks covered folder/archive import, reference reuse, custom QC, preflight back-navigation, run/cancel, progress tracking, multi-method comparison, export, and responsive layout across 355–1,440 px viewports.

*Scope note: These software checks verify ingestion, formatting, and deterministic local replay under the tested environment; they do not establish prediction accuracy, cross-hardware equivalence, or external biological validation.*
