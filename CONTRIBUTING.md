# Contributing to SpaAnno

[Home](README.md) · [简体中文](CONTRIBUTING_CN.md)

## Report a problem

Open a [GitHub issue](https://github.com/GaoChuanjun-CompBio/SpaAnno/issues) with the SpaAnno version, operating system, Python version, command or workbench action, expected result, and actual result. A small synthetic input is usually sufficient. Replace personal file paths and sample identifiers. Keep patient data, credentials, and session URLs private.

## Test a change

Use a fresh environment, install the project in editable mode, and run the tests for the affected component.

```sh
python -m pip install -e .
python -m unittest discover -s tests -v
python workbench.py --export local/SpaAnno
cd local/SpaAnno
python -m unittest discover -s tests -v
```

Use a new export directory when repeating the workbench tests. Run the examples in the [README](README.md) if you change CLI or file behavior. Update both language guides when changing user-facing behavior.

## Propose a change

Explain the use case, the smallest change that addresses it, and how to check it. For numerical changes, describe the units, missing-value handling, comparison dataset, device, and tolerance. Separate algorithm changes from formatting changes. Only submit material you have permission to share under the project's [license](LICENSE).
