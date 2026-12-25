"""Start or export SpaAnno's local workbench from a source checkout."""
from __future__ import annotations

import argparse
import os
from pathlib import Path
import runpy
import shutil
import sys
import tempfile


ROOT = Path(__file__).resolve().parent


def assemble(target: Path) -> None:
    """Share one copy of the computational modules between the CLI and browser."""
    if target.exists():
        raise FileExistsError(f"Choose a new export directory: {target}")
    excluded = shutil.ignore_patterns(
        "__pycache__", "*.pyc", "*.pyo", ".pytest_cache", "*.egg-info", ".venv", ".DS_Store"
    )
    shutil.copytree(ROOT / "workbench", target, ignore=excluded)
    for package in ("spaanno", "spaanno_refine"):
        shutil.copytree(ROOT / "src" / package, target / "src" / package, ignore=excluded)
    for name in ("pyproject.toml", "PACKAGE.md", "LICENSE"):
        shutil.copy2(ROOT / name, target / name)


def main() -> None:
    if sys.argv[1:2] == ["--export"]:
        parser = argparse.ArgumentParser(description="Export a standalone workbench source tree.")
        parser.add_argument("--export", required=True, type=Path, metavar="NEW_DIRECTORY")
        target = parser.parse_args().export.resolve()
        if target.is_relative_to(ROOT / "workbench") or target.is_relative_to(ROOT / "src"):
            parser.error("Export outside the workbench/ and src/ directories.")
        try:
            assemble(target)
        except FileExistsError as exc:
            parser.error(str(exc))
        print(target)
        return
    with tempfile.TemporaryDirectory(prefix="spaanno-") as folder:
        local = Path(folder) / "SpaAnno"
        assemble(local)
        # Keep optional installations outside the temporary application tree.
        extras = ROOT / "optional"
        os.environ.setdefault("SPAANNO_SOURCES", str(extras / "sources"))
        spage = extras / "SpaGE"
        if spage.is_dir() and not spage.is_symlink():
            to = local.parent / "optional" / "SpaGE"
            to.mkdir(parents=True)
            for item in ("main.py", "dimensionality_reduction.py", "principal_vectors.py",
                         "README.txt", "LICENSE"):
                source = spage / item
                if source.is_file() and not source.is_symlink():
                    shutil.copyfile(source, to / item)
        sys.path[:0] = [str(local), str(local / "src")]
        runpy.run_path(str(local / "server.py"), run_name="__main__")


if __name__ == "__main__":
    main()
