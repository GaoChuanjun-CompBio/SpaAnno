# Installation and device selection

[Home](README.md) · [简体中文](SETUP_CN.md) · [CLI](CLI.md) · [Workbench](WORKBENCH.md)

## Choose a distribution

| Distribution | Run from | Includes |
|---|---|---|
| Repository or source ZIP | Folder containing `workbench.py` | Python library, CLI, browser workbench, examples, and tests |
| `spaanno-1.0.0-py3-none-any.whl` | Any working folder | Python library and CLI, including the built-in `refine` example |
| `SpaAnno_Local.zip` | Extracted folder containing `server.py` | Standalone workbench source, computational modules, and synthetic examples |

Use a 64-bit Python interpreter. The package supports Python 3.11 or newer. The examples below use 3.12. Installing dependencies requires access to a package index or a local wheel collection.

### Windows PowerShell

Run in the source directory. These commands use the environment's interpreter directly.

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install .
.\.venv\Scripts\spaanno.exe doctor
.\.venv\Scripts\python.exe workbench.py
```

For the standalone workbench, use `server.py` in place of `workbench.py`. Run `.\.venv\Scripts\spaanno.exe refine --help` to inspect the correction command.

### Linux and macOS

```sh
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install .
spaanno doctor
```

To install the wheel instead, activate a fresh environment and use `python -m pip install ./spaanno-1.0.0-py3-none-any.whl` from its directory. A wheel installation can generate example CSVs with `spaanno refine --example example_input`.

## Choose a device

- **CPU**. The default install works on CPU. Set `--backend cpu` for a CPU run of `annotate` or `enhance`.
- **NVIDIA CUDA**. Install a CUDA-enabled build of PyTorch compatible with your driver, then install SpaAnno. Select `--backend cuda` or use the default `auto`.
- **DirectML**. On a compatible Windows PC, use `python -m pip install ".[directml]"` in a fresh environment. Avoid mixing ONNX Runtime variants in one environment.
- **Automatic selection**. SpaAnno probes CUDA, Windows DirectML, and CPU in that order. Some stages use CPU even when an accelerator is available. The independent `refine` command runs on CPU.

For a comparison across machines, record the device, versions, seed, and thread count. [Tested numerical packages](requirements/tested-py312.txt) are available as constraints for a Python 3.12 environment with compatible wheels. Run `python -m pip install -c requirements/tested-py312.txt .` to use them. If your system needs a different PyTorch build, use the project dependencies in `pyproject.toml` instead.

<a id="troubleshooting"></a>
## Troubleshooting

| Symptom | What to check |
|---|---|
| The shell cannot find `spaanno` | Activate the environment that installed the package. The module entry points are `python -m spaanno` and `python -m spaanno_refine`. |
| The program cannot find the raw count layer | Inspect `layers["counts"]` and `X`. If `X` holds raw counts, set `--reference-layer X --query-layer X` as appropriate. |
| No genes overlap | Check species, gene identifiers, and duplicate names. Map identifiers explicitly before fitting. |
| No measured cell count for a spot | Use `--projection-only` for projection. Use `--per-cell` only if the expression values already use a per-cell scale. |
| A target is missing throughout a section | Use reference projection. Local correction requires measurements of that target on the same section. |
| The requested output exists | Choose a new path. Keep completed analyses intact for comparison. |
| A method is unavailable in the workbench | Read the method's environment report and the [optional dependency guide](workbench/OPTIONAL.md). |

[Report a reproducible issue](CONTRIBUTING.md) with a small synthetic example.
