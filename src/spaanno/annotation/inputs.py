"""Inputs and reference sampling for the frozen composition estimator."""
from dataclasses import dataclass
from pathlib import Path

import anndata as ad
import h5py
import numpy as np
import pandas as pd
from scipy import sparse


@dataclass
class Counts:
    matrix: sparse.csr_matrix
    rows: pd.Index
    genes: pd.Index
    labels: np.ndarray | None = None
    donor: np.ndarray | None = None
    section: np.ndarray | None = None
    xy: np.ndarray | None = None


def _column(group, key):
    if key not in group:
        raise ValueError(f"Missing {group.name}/{key}")
    return ad.io.read_elem(group[key])


def _ids(group):
    key = group.attrs["_index"]
    if isinstance(key, bytes):
        key = key.decode()
    ids = pd.Index(_column(group, key)).astype(str)
    if not len(ids) or not ids.is_unique or any(not v.strip() for v in ids):
        raise ValueError(f"{group.name} identifiers must be nonempty and unique")
    return ids


def _strings(group, key, missing_allowed=False):
    values = pd.Series(_column(group, key), dtype="string").str.strip().replace("", pd.NA)
    if not missing_allowed and values.isna().any():
        raise ValueError(f"Missing values in {group.name}/{key}")
    return values.fillna("__other__").to_numpy(dtype=str)


def read_counts(path, layer, label_key=None, spatial=False, donor_key=None, section_key="section"):
    """Read counts and requested columns; target cell-type labels are never read."""
    with h5py.File(path, "r") as f:
        node = "X" if layer == "X" else "layers/" + layer
        if node not in f:
            raise ValueError(f"{Path(path).name}: no {node}; for raw counts in X, specify layer X")
        counts = sparse.csr_matrix(ad.io.read_elem(f[node]))
        ids, genes = _ids(f["obs"]), _ids(f["var"])
        labels = _strings(f["obs"], label_key, True) if label_key else None
        donor = _strings(f["obs"], donor_key) if donor_key else None
        sections, xy = None, None
        if spatial:
            sections = _strings(f["obs"], section_key)
            if "obsm/spatial" not in f:
                raise ValueError("Spatial donor mode requires obsm['spatial'] in each input")
            xy = np.asarray(ad.io.read_elem(f["obsm/spatial"]), dtype=float)
            if xy.shape != (len(ids), 2) or not np.isfinite(xy).all():
                raise ValueError("Spatial coordinates must have two finite entries per row")
    v = counts.data
    if (counts.shape != (len(ids), len(genes)) or not np.isfinite(v).all()
            or (v < 0).any() or not np.array_equal(v, np.rint(v))):
        raise ValueError("Expression must contain finite nonnegative raw integer counts")
    return Counts(counts, ids, genes, labels, donor, sections, xy)


def align(reference, query, donor_mode, minimum=25, limit=1000):
    """Use the paper's reference-specific panel conventions."""
    if donor_mode:
        common = reference.genes[reference.genes.isin(query.genes)]
        left = reference.genes.get_indexer(common)
        right = query.genes.get_indexer(common)
    else:
        reference_ids, query_ids = reference.genes.str.upper(), query.genes.str.upper()
        if not query_ids.is_unique:
            raise ValueError("Query genes are ambiguous after uppercasing")
        unique = ~reference_ids.duplicated(keep=False)
        positions = pd.Series(np.flatnonzero(unique), index=reference_ids[unique])
        common = positions.index.intersection(query_ids).sort_values()
        common = common[~common.str.lower().str.startswith(("blank", "negcontrol", "negativecontrol", "empty", "unused"))]
        left = positions.loc[common].to_numpy(dtype=int)
        right = query_ids.get_indexer(common)
    if not len(common):
        raise ValueError("Reference and query have no shared gene identifiers")
    r, q = reference.matrix[:, left], query.matrix[:, right]
    if not donor_mode:
        use = (np.asarray(r.sum(0)).ravel() > 0) & (np.asarray(q.sum(0)).ravel() > 0)
        r, q, common = r[:, use], q[:, use], common[use]
    valid = np.asarray(r.sum(1)).ravel() > 0
    valid &= ~np.isin(reference.labels, ["__other__", "__unassigned__"])
    rng = np.random.default_rng(42)
    selected, populations = [], {}
    for label in sorted(set(reference.labels[valid])):
        ix = np.flatnonzero(valid & (reference.labels == label))
        if len(ix) >= minimum:
            populations[str(label)] = len(ix)
            selected.extend(rng.choice(ix, min(len(ix), limit), replace=False))
    if len(populations) < 2:
        raise ValueError(f"At least two annotated types need {minimum} positive reference cells each on the shared panel")
    chosen = np.sort(selected)
    if donor_mode:
        use = np.asarray(r[chosen].sum(0)).ravel() > 0
        r, q, common = r[:, use], q[:, use], common[use]
    if len(query.rows) < 2 or (np.asarray(q.sum(1)).ravel() <= 0).any():
        raise ValueError("At least two query locations with positive counts on the shared panel are required")
    return r, q, common, chosen, populations
