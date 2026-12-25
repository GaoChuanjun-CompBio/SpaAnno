"""Physical neighbourhoods in a single section, in true planar coordinates.

Coordinate units, translations and rotations should not affect the graph. On
regular lattices a shell of equidistant neighbours is never split by row order.
"""
import numpy as np
from scipy.spatial import cKDTree
from scipy import sparse


def _points(a):
    x = np.asarray(a, dtype=np.float64)
    if x.ndim != 2 or x.shape[1] != 2 or not len(x) or not np.isfinite(x).all():
        raise ValueError("Expected a nonempty array of finite planar coordinates.")
    if len(np.unique(x, axis=0)) != len(x):
        raise ValueError("Duplicate spatial coordinates within a section.")
    return x


def row_normalize(a, identity=False):
    a = sparse.csr_matrix(a, dtype=np.float64)
    z = a.sum(axis=1).A1
    if identity:
        a = a + sparse.diags((z == 0).astype(float))
    return (sparse.diags(np.divide(1., z, out=np.ones_like(z), where=z > 0)) @ a).tocsr()


def layout(xy):
    """Describe observed geometry, without reading a technology or a sample name."""
    x = _points(xy)
    if len(x) == 1:
        return dict(shape="singleton", spacing=None, median_degree=0)
    t = cKDTree(x)
    d, j = t.query(x, k=min(9, len(x)))
    spacing = float(np.median(d[:, 1]))
    d, j = d[:, 1:] / spacing, j[:, 1:]
    shell = (d <= 1.13) & (d >= .87)
    degree = shell.sum(axis=1)
    angle = np.arctan2(x[j, 1] - x[:, 1:2], x[j, 0] - x[:, 0:1])
    hi = float(np.mean((d[:, 0] > .87) & (d[:, 0] < 1.13)))
    scores = {k: float(abs(np.mean(np.exp(1j*k*angle[shell])))) if shell.any() else 0. for k in (2, 4, 6)}
    shape = "irregular"
    if hi > .65 and len(x) >= 4 and scores[2] < .85:
        if scores[4] >= .82 and scores[4] > scores[6]:
            shape = "square"
        elif scores[6] >= .82 and scores[6] > scores[4]:
            shape = "hexagonal"
    return dict(shape=shape, spacing=spacing, median_degree=float(np.median(degree)),
                first_shell_fraction=hi, fourfold=scores[4], sixfold=scores[6])


def local_graph(xy, radius=None):
    """Observed first shell on a lattice, locally weighted neighbours elsewhere."""
    info = layout(xy)
    if info["spacing"] is None:
        return sparse.eye(1, format="csr"), info
    x = np.asarray(xy, dtype=np.float64)
    t = cKDTree(x)
    regular = info["shape"] in ("square","hexagonal")
    r = (1.18 if regular else 2.15) if radius is None else float(radius)
    edge = t.sparse_distance_matrix(t, r * info["spacing"]*(1+1e-10),output_type="coo_matrix")
    ix = edge.data > 0
    z = edge.data[ix] / info["spacing"]
    if regular and r < 1.35:
        w = np.ones_like(z)
    else:
        w = np.exp(-.5*(z / max(r*.52, .8))**2)
    graph = sparse.coo_matrix((w, (edge.row[ix],edge.col[ix])),shape=edge.shape)
    return row_normalize(graph, identity=True), info


def weighted_graph(graph, fractions, bandwidth):
    """Downweight edges between sharply dissimilar expression-derived profiles."""
    if bandwidth is None:
        return graph
    a = graph.tocoo(copy=True)
    f = np.sqrt(np.maximum(fractions,0.))
    delta = ((f[a.row]-f[a.col])**2).sum(axis=1) * .5
    a.data *= np.exp(-np.minimum(50.,delta / (2*max(float(bandwidth),1e-6)**2)))
    return row_normalize(a, identity=True)


def smooth(fractions, xy, strength=.50, steps=2, bandwidth=.40, radius=None):
    a, info = local_graph(xy, radius)
    w = weighted_graph(a, fractions, bandwidth)
    z = np.array(fractions, copy=True, dtype=np.float64)
    for _ in range(steps):
        z = (1. - strength)*z + strength*(w@z)
    return z, info

