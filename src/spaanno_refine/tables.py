"""File interface. Site IDs are strings. Coordinate order defines output order."""
from __future__ import annotations

import csv
import hashlib
import json
import shutil
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
import scipy
from spaanno import __version__
from . import refine_projection

BASE = ("counts.csv", "coords.csv", "projection.csv")
INPUTS = BASE + ("observed.csv", "mask.csv")


def _read(path):
    if not path.is_file():
        raise ValueError(f"Missing file: {path.name}")
    with path.open(encoding="utf-8-sig", newline="") as stream:
        header = next(csv.reader(stream), [])
    if len(header) < 2 or header[0] != "site":
        raise ValueError(f"{path.name}: first column must be site, followed by data.")
    if (len(set(c.casefold() for c in header)) != len(header)
            or any(not c or c != c.strip() for c in header)):
        raise ValueError(f"{path.name}: duplicate, blank or padded column names.")
    table = pd.read_csv(path, dtype=str, encoding="utf-8-sig", keep_default_na=False,
                        skip_blank_lines=True, on_bad_lines="error")
    if not isinstance(table.index, pd.RangeIndex):
        raise ValueError(f"{path.name}: unexpected extra columns.")
    table = table.set_index("site")
    if table.empty or table.index.has_duplicates or any(
            not x or x != x.strip() for x in table.index):
        raise ValueError(f"{path.name}: site IDs must be unique, nonempty strings without outer spaces.")
    return table


def _real(t, label, missing=False, positive=True):
    if missing:
        t = t.apply(lambda col: col.mask(col.str.strip().str.casefold().isin({"", "na", "nan"})))
    try:
        a = t.apply(pd.to_numeric, errors="raise").to_numpy(dtype=float)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{label}: expected numeric values.") from exc
    if np.isinf(a).any() or (not missing and np.isnan(a).any()) or (positive and (a < 0).any()):
        raise ValueError(f"{label}: check for missing, negative or infinite values.")
    return a


def read_inputs(folder):
    folder = Path(folder)
    names = [name for name in ("observed.csv", "mask.csv") if (folder / name).is_file()]
    if len(names) != 1:
        raise ValueError("Provide exactly one of observed.csv or mask.csv.")
    files = BASE + tuple(names)
    hashes = {k: hashlib.sha256((folder / k).read_bytes()).hexdigest() for k in files if (folder / k).is_file()}
    counts, coords, prediction, outcomes = [_read(folder / k) for k in files]
    for name, data in zip(("counts.csv", "projection.csv", names[0]), (counts, prediction, outcomes)):
        if set(data.index) != set(coords.index):
            raise ValueError(f"{name}: site IDs must match coords.csv, including rows with missing targets.")
    if not {"x", "y"}.issubset(coords) or set(coords) - {"x", "y", "section", "role"}:
        raise ValueError("coords.csv requires site,x,y and optional section,role.")
    if "section" not in coords:
        coords["section"] = "1"
    if "role" not in coords:
        coords["role"] = "use"
    if any(not v or v != v.strip() for v in coords.section) or not coords.role.isin(["use", "buffer"]).all():
        raise ValueError("Use non-empty section IDs and role=use or buffer.")
    xy = _real(coords[["x", "y"]], "coords.csv", positive=False)
    coords["x"], coords["y"] = xy[:, 0], xy[:, 1]
    if coords.duplicated(["section", "x", "y"]).any():
        raise ValueError("Duplicate coordinates within a section.")
    sites, genes = coords.index, prediction.columns
    if set(genes) != set(outcomes.columns):
        raise ValueError("Target genes must match projection.csv exactly.")
    t = outcomes.loc[sites, genes]
    if names[0] == "mask.csv":
        if not set(genes).issubset(counts.columns):
            raise ValueError("mask.csv requires every target gene in counts.csv.")
        mask = _real(t, "mask.csv")
        if not np.isin(mask, [0., 1.]).all():
            raise ValueError("mask.csv: 1 = measured, 0 = predict. Only these values are valid.")
        obs = _real(counts.loc[sites, genes], "target counts", True)
        obs[mask == 0] = np.nan
        if np.isnan(obs[mask == 1]).any():
            raise ValueError("Missing measurement with mask=1.")
        counts = counts.drop(columns=genes)
    else:
        obs = _real(t, names[0], True)
    if set(g.casefold() for g in genes).intersection(g.casefold() for g in counts.columns):
        raise ValueError("Target gene in fit counts. Remove target columns or use mask.csv.")
    if not len(counts.columns):
        raise ValueError("Supply at least one non-target gene.")
    x = _real(counts.loc[sites], "counts.csv")
    p = _real(prediction.loc[sites], "projection.csv")
    if any(hashlib.sha256((folder / k).read_bytes()).hexdigest() != old for k, old in hashes.items()):
        raise ValueError("An input changed during reading. Save the files and retry.")
    return coords, genes, x, xy, p, obs, hashes


def compute(folder):
    coords, genes, x, xy, p, obs, hashes = read_inputs(folder)
    updated = np.full_like(p, np.nan)
    target = np.isnan(obs)
    buffer = (coords.role.values == "buffer")
    if np.any(np.isfinite(obs[buffer])):
        raise ValueError("Buffer sites must have blank observations or mask=0 for all targets.")
    groups = []
    for section, rows in coords.groupby("section", sort=False).indices.items():
        by_mask = {}
        for g in range(len(genes)):
            by_mask.setdefault(target[rows, g].tobytes(), []).append(g)
        for columns in by_mask.values():
            missing = target[rows, columns[0]]
            i = np.flatnonzero(~missing & ~buffer[rows])
            j = np.flatnonzero(missing & ~buffer[rows])
            if not len(j):
                continue
            if len(i) < 3:
                raise ValueError(f"Section {section}, gene {genes[columns[0]]}: need at least 3 measured sites.")
            a = refine_projection(x[rows], xy[rows], p[np.ix_(rows, columns)], i,
                                  obs[np.ix_(rows[i], columns)], j)
            updated[np.ix_(rows[j], columns)] = a
            groups.append({"section": str(section), "genes": list(genes[columns]),
                           "visible_sites": len(i), "held_sites": len(j)})
    ix = np.isfinite(updated)
    if not ix.any():
        raise ValueError("No sites to predict. Leave missing targets blank or use mask=0.")
    assert np.array_equal(ix, target & ~buffer[:, None])
    data = {"format": 1, "method": "SpaAnno single local residual update",
            "version": __version__, "backend": "CPU", "deterministic": True,
            "numpy": np.__version__, "scipy": scipy.__version__, "pandas": pd.__version__,
            "sites": len(p), "targets": len(genes), "sections": int(coords.section.nunique()),
            "non_target_genes": x.shape[1], "buffer_sites": int(buffer.sum()),
            "updated_entries": int(ix.sum()), "measured_entries": int(np.isfinite(obs).sum()),
            "measured_zeros": int((obs == 0).sum()), "groups": groups, "input_sha256": hashes}
    return coords, genes, p, obs, updated, data


def run(input_dir, out_dir):
    """Write all results or leave no output. Never overwrite a file or folder."""
    out_dir = Path(out_dir)
    if out_dir.exists() or out_dir.is_symlink():
        raise FileExistsError("Choose a new output directory.")
    coords, genes, p, obs, a, report = compute(input_dir)
    out_dir.parent.mkdir(parents=True, exist_ok=True)
    tmp = Path(tempfile.mkdtemp(dir=out_dir.parent, prefix=".refine-"))
    try:
        for name, values in (("updated", a), ("completed", np.where(np.isfinite(obs), obs, a)),
                             ("change", a - p)):
            pd.DataFrame(values, index=coords.index, columns=genes).to_csv(tmp / (name + ".csv"))
        from .maps import compare_svg
        (tmp / "comparison.svg").write_text(compare_svg(coords, genes, p, a), encoding="utf-8")
        report["output_sha256"] = {
            f.name: hashlib.sha256(f.read_bytes()).hexdigest() for f in sorted(tmp.iterdir())}
        (tmp / "report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2,
                                                     allow_nan=False) + "\n", encoding="utf-8")
        if out_dir.exists():
            raise FileExistsError("Choose a new output directory.")
        tmp.rename(out_dir)
    finally:
        if tmp.exists():
            shutil.rmtree(tmp)
    return report


def make_example(folder):
    """Create two artificial expression fields. The demo contains no tissue data."""
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=False)
    xx, yy = np.meshgrid(np.arange(-12, 13), np.arange(-9, 10))
    valid = ((xx/12.3)**2+(yy/9.4)**2 < 1) & ~((xx > 7) & (yy > 3))
    x, y = xx[valid], yy[valid]
    site = pd.Index([f"s{i:04d}" for i in range(len(x))], name="site")
    region = (x + 2*np.sin(y/3) > 0).astype(float)
    ring = np.exp(-((x-3)**2+(y+2)**2)/22)
    p = np.column_stack([4. + .12*x + .7*region, 2. + .12*y + ring])
    obs = np.maximum(0., np.rint(p + np.column_stack([
        2.7*region - 1.7 + 3.2*ring, 3.6*ring - .8*region])))
    obs[(x*3+y*2)%7 > 1, 0] = np.nan
    obs[(x+y*3)%5 > 0, 1] = np.nan
    pd.DataFrame({"x": x, "y": y}, index=site).to_csv(folder/"coords.csv")
    pd.DataFrame({"FitA": 8 + 15*region, "FitB": (38*ring+1).round(),
                  "FitC": 24-17*region}, index=site).to_csv(folder/"counts.csv")
    for name, a in (("projection", p), ("observed", obs)):
        pd.DataFrame(a, index=site, columns=["GeneA", "GeneB"]).to_csv(folder/(name+".csv"))

