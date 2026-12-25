"""Supervised composition transfer from independent annotated source specimens."""


import hashlib
import numpy as np
import pandas as pd
from scipy import sparse

from . import fusion, transfer


def training_grids(counts, coordinates, sections, labels, classes, width, offset):
    """Aggregate a shifted rectangular grid separately within each section."""
    xy = np.floor((coordinates + np.asarray(offset) * width) / width).astype(np.int64)
    ids = [f"{s}:{i}:{j}" for s, (i, j) in zip(sections, xy, strict=True)]
    codes, axis = pd.factorize(np.asarray(ids), sort=True)
    membership = sparse.csr_matrix(
        (np.ones(len(codes), dtype=np.int32), (codes, np.arange(len(codes)))),
        shape=(len(axis), len(codes)),
    )
    sizes = np.bincount(codes)
    grids = (membership @ counts).tocsr()
    keep = (sizes >= 5) & (np.asarray(grids.sum(axis=1)).ravel() > 0)
    if not np.any(keep):
        raise ValueError("A training donor produced no eligible grids; check grid width and coordinate units")
    grids, sizes = grids[keep], sizes[keep]
    hot = np.column_stack([labels == c for c in classes] + [~np.isin(labels, classes)]).astype(int)
    fractions = (membership[keep] @ hot) / sizes[:, None]
    return grids, pd.Index(axis[keep]), fractions, sizes


def spatial_parts(reference, target, ref_counts, query, classes, width, limit=None):
    if limit is not None and limit < 1:
        raise ValueError("Training grid limit must be a positive integer.")
    if width is None or not np.isfinite(width) or width <= 0:
        raise ValueError("Spatial donors require a positive --grid-width in the reference coordinate units")
    if len(np.unique(reference.donor)) < 2:
        raise ValueError("At least two independent labelled training donors are required for spatial transfer")
    if not np.array_equal(target.xy, np.rint(target.xy)):
        raise ValueError("For donor transfer, target obsm['spatial'] must give integer grid indices")
    target_ids = pd.Index([f"{s}:{i}:{j}" for s, (i, j) in zip(target.section, target.xy.astype(int), strict=True)])
    if not target_ids.is_unique:
        raise ValueError("Query grid coordinates must be unique within each section")
    blocks = {}
    for name in sorted(set(reference.donor)):
        take = reference.donor == name
        blocks[name] = []
        for offset in ((0., 0.), (.5, 0.), (0., .5), (.5, .5)):
            grid, ids, truth, sizes = training_grids(
                ref_counts[take], reference.xy[take], reference.section[take],
                reference.labels[take], classes, width, offset,
            )
            if limit is not None and len(ids) > limit:
                # Deterministic, outcome-independent subsampling of each training origin.
                # This never limits the target query.
                key = lambda i: hashlib.sha256((str(name)+"|"+ids[i]).encode()).digest()
                rows = np.sort(sorted(range(len(ids)), key=key)[:limit])
                grid, ids, truth, sizes = grid[rows], ids[rows], truth[rows], sizes[rows]
            blocks[name].append((grid.toarray().astype("f4"), ids, truth.astype("f4"), sizes))
    return transfer.components(blocks, query.toarray(), target_ids, classes)


def integrate(reference_fraction, index, classes, components):
    names = classes + ["__other__"]
    if isinstance(reference_fraction, pd.DataFrame):
        if not (reference_fraction.index.equals(pd.Index(index))
                and list(reference_fraction.columns) == names):
            raise ValueError("Reference estimates and donor output have different axes.")
    prediction, info = fusion.predict(components, reference_fraction)
    frame = pd.DataFrame(prediction, index=index, columns=names)
    info["feature_sets"] = [k[0] for k in transfer.RECIPES]
    return frame, info
