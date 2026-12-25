# SpaAnno local workbench

[简体中文](README_CN.md) · [User guide](GUIDE_EN.md) · [Import formats](IMPORT_FORMATS.md) · [Optional methods](OPTIONAL.md) · [CLI](CLI.md) · [Methods](METHODS.md)

Inspect cell-type proportions and gene expression on a tissue section. The browser connects to a Python process on your computer. Synthetic examples are included for each analysis.

![Cell-type proportions in the local workbench](images/home.png)

## Open the application

**From a Git checkout**. Run `python workbench.py` from the repository root after installing SpaAnno there. To make a standalone copy, use `python workbench.py --export local/SpaAnno`. Run the commands below in that copy or in the extracted `SpaAnno_Local.zip` folder.

**Standalone source**. Look for `server.py`, `pyproject.toml`, and `src/` in the same folder. On Windows, start PowerShell there.

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install .
.\.venv\Scripts\python.exe server.py
```

After installation, double-click `start.cmd` on Windows. For macOS or Linux, run the following commands.

```sh
python3.12 -m venv .venv
.venv/bin/python -m pip install .
.venv/bin/python server.py
```

Use the top-right language switch for English. Keep the terminal open. Use Ctrl+C to stop the server. Results are stored in `~/SpaAnno/runs` unless you specify `--workdir`. The local session link is private.

## First analysis

1. Open a [synthetic example](demo/README.md) and select a cell type or gene.
2. Choose a task, then import a folder or compressed archive. Check the count layers, gene identifiers, tissue, labels, and coordinate units. Use advanced parameters to override automatic choices.
3. Review the input report and preview the time estimate. Start the run, inspect coverage, and export the results. A replay archive can contain input matrices and sample identifiers.

## Already have a predicted map?

Choose **Refine maps** and run the example. To work with your own predictions, follow the [four-file input guide](REFINE.md). No reference model needs to be fitted again.

![Local correction in the browser](images/correction.png)

[Import checks](IMPORT_CHECKS.md) · [GitHub](https://github.com/GaoChuanjun-CompBio/SpaAnno) · [Zenodo](https://doi.org/10.5281/zenodo.25403710) · [MIT license](LICENSE)
