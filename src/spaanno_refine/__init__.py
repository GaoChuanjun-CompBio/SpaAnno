"""One local residual update for a fixed expression projection."""
from __future__ import annotations

import numpy as np
from spaanno.enhancement.residual import _support, _local_scale
from spaanno.neighborhood import layout

__all__ = ["refine_projection", "refine_tables"]


def _matrix(value, name):
    array = np.asarray(value)
    if array.ndim != 2 or not array.size or array.dtype.kind not in "fiu":
        raise ValueError(f"{name}: supply a non-empty two-dimensional numeric array.")
    array = np.asarray(array, dtype=np.float64)
    if not np.isfinite(array).all() or (name != "xy" and array.min() < 0):
        raise ValueError(f"{name}: require finite values and nonnegative expression.")
    return array


def _indices(value, n, name):
    v = np.asarray(value)
    if v.ndim != 1 or not v.size or v.dtype.kind not in "iu":
        raise ValueError(f"{name}: supply non-empty one-dimensional integer indices.")
    if isinstance(value, (list, tuple)) and any(isinstance(x, (bool, np.bool_)) for x in value):
        raise ValueError(f"{name}: convert boolean masks with flatnonzero.")
    if v.min() < 0 or v.max() >= n or len(np.unique(v)) != len(v):
        raise ValueError(f"{name}: duplicate or out-of-range indices.")
    return v.astype(np.intp, copy=False)


def refine_projection(fit_counts, xy, projection, visible, observed, held):
    """Return an array of shape (len(held), g), in held order, for one section.

    fit_counts: n x p non-target counts. Exclude all target genes.
    xy: n x 2 distinct physical coordinates, with the same units on both axes.
    projection: n x g fixed nonnegative predictions, on the same linear scale
        as observed. Prepare these without accessing outcomes at held sites.
    visible, held: disjoint, unique integer indices; at least 3 visible rows
        and 1 held row. Omit buffer sites from both sets.
    observed: len(visible) x g measured values in visible order, including zeros.

    All g columns share this split and contribute to the pooled slope.
    Call separately for different sections or different observation masks.
    Use refine_tables for labelled files with mixed masks or sections.
    """
    x, coords, p, y = (_matrix(v, name) for v, name in (
        (fit_counts, "fit_counts"), (xy, "xy"), (projection, "projection"), (observed, "observed")))
    i = _indices(visible, len(x), "visible")
    j = _indices(held, len(x), "held")
    if len(i) < 3:
        raise ValueError("At least 3 visible sites are required per section and mask.")
    if np.intersect1d(i, j).size:
        raise ValueError("Visible and held indices overlap.")
    if coords.shape != (len(x), 2) or len(p) != len(x) or y.shape != (len(i), p.shape[1]):
        raise ValueError("Check row alignment, two coordinate columns and observed target columns.")
    if len(np.unique(coords, axis=0)) != len(x):
        raise ValueError("Duplicate coordinates within a section.")
    with np.errstate(over="raise", invalid="raise"):
        phi = np.sqrt(x / np.maximum(x.sum(1, keepdims=True), 1.e-12))
        geom = layout(coords)
        same, _ = _support(coords, phi, i, i, geom)
        links, fade = _support(coords, phi, i, j, geom)
        e = y - p[i]
        beta = _local_scale(e, same)
        out = np.maximum(0., p[j] + beta * (fade + (1. - fade) * beta) * (links @ e))
    if not np.isfinite(out).all():
        raise FloatingPointError("Nonfinite update. Check counts and coordinate units.")
    return out


def refine_tables(input_dir, out_dir):
    """Read labelled CSV files, group masks, and write a new result directory."""
    from .tables import run
    return run(input_dir, out_dir)

