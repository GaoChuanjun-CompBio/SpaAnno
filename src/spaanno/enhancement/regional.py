"""Region-scale prediction of residual structure from observed fit genes.

The target matrix is never used to select sites, choose features, qualify a
section or set a bandwidth. Only the visible-row residuals enter the regression.
There is no dependence on patient names, test batch size, pathology or labels.
"""
import numpy as np
from scipy import sparse
from scipy.linalg import solve
from scipy.spatial import cKDTree


def _center_scale(x):
    x = x - x.mean(0)
    return x / np.sqrt(max(1.e-12, np.sum(x*x)/len(x)))


def _neighbor_gain(profile, graph):
    """Reduction in squared discrepancy vs a constant, using non-self edges."""
    live = graph.diagonal() == 0
    if not live.any():
        return 0.
    v = profile - profile[live].mean(axis=0)
    # A constant normalized profile can retain a spurious mean residual at machine precision.
    if np.sum(v[live]**2) <= 1.e-12:
        return 0.
    m = graph @ v
    dot = np.sum(v*m, axis=1)
    norm = np.sum(m*m, axis=1)
    return float((2.*dot[live]-norm[live]).sum() / max(np.sum(v[live]**2), 1.e-12))


def _planar_count(xy, tree, pitch):
    # A 2-D neighborhood has two independent directions. Avoid angles,
    # orientation labels and arbitrary tie breaking on regular lattices.
    edge = tree.sparse_distance_matrix(tree, pitch*1.5*(1.+1.e-10), output_type="coo_matrix")
    d = (xy[edge.col]-xy[edge.row])/pitch
    a, b = d.T
    xx = np.bincount(edge.row, weights=a*a, minlength=len(xy))
    xy0 = np.bincount(edge.row, weights=a*b, minlength=len(xy))
    yy = np.bincount(edge.row, weights=b*b, minlength=len(xy))
    return int(np.count_nonzero(xx*yy-xy0**2 > 1.e-8*(xx+yy)**2))


def _profile_graph(tree, pitch):
    """Gaussian weights including the center. Truncate at 2.5 bandwidths."""
    width = 3.*pitch
    a = tree.sparse_distance_matrix(tree, 2.5*width*(1.+1.e-10), output_type="coo_matrix")
    a.data = np.exp(-.5*(a.data/width)**2)
    a = a.tocsr()
    return sparse.diags(1./a.sum(1).A1) @ a


def _field(design, visible, hidden, residual):
    """Fit a single centered ridge on visible residuals, then predict both sets."""
    x = design[visible]
    center = x.mean(0)
    x = x - center
    m = x.T @ x
    m.flat[::len(m)+1] += 3.*np.trace(m)/len(x) + 1.e-9
    beta = solve(m, x.T @ residual, assume_a="pos", check_finite=False)
    return .5 * (x @ beta), .5 * ((design[hidden]-center) @ beta)


def _regional_update(design, graph, visible, hidden, errors, base, local,
                     *, use_visible=True, use_detail=True):
    """Remove the smooth part of the local increment before adding its detail.

    All measurements entering the two terms below are visible. The hidden set
    contains the entire complement, including guard-band sites. Coordinates
    and fit-panel features at those sites are available by design.
    """
    fitted, shift = _field(design, visible, hidden, errors)
    coarse = base + shift
    block = graph[hidden, :]
    observed = block[:, visible]
    if use_visible:
        coarse_update = .5 * (observed @ (errors-fitted))
    else:
        coarse_update = 0.
    if use_detail:
        internal = block[:, hidden]
        # Every diagonal entry is positive because the kernel includes itself.
        subtotal = np.asarray(internal.sum(1))
        increment = local - coarse
        detail = increment - (internal @ increment) / np.maximum(1.e-15, subtotal)
        confidence = np.sqrt(np.clip(np.asarray(observed.sum(1)), 0., 1.))
        return coarse + coarse_update + confidence*detail
    return coarse + coarse_update


class RegionalField:
    """Estimate a spatial trend while retaining fine-scale local adjustments."""

    def __init__(self, counts, model):
        x = np.asarray(counts, dtype=np.float64)
        self.n_features = int(x.shape[1])
        self.strength = max(0., float(model.mismatch-model.density))
        self.graph = None
        self.design = None
        self.support = None
        self.gain = None
        self.pitch = None
        if not self.strength:
            self.reason = "small_mismatch_or_dense"
            return
        if len(x) <= self.n_features:
            self.reason = "too_few_fit_sites"
            return
        profile = np.sqrt(x / np.maximum(x.sum(1, keepdims=True), 1.))
        self.gain = _neighbor_gain(profile, model.spatial_graph)
        if self.gain <= 0.:
            self.reason = "no_profile_gain"
            return
        xy = np.asarray(model.coordinates, dtype=np.float64)
        tree = cKDTree(xy)
        self.pitch = float(np.median(tree.query(xy, k=2)[0][:, 1]))
        if not np.isfinite(self.pitch) or self.pitch <= 0.:
            self.reason = "invalid_spacing"
            return
        self.support = _planar_count(xy, tree, self.pitch)
        if self.support <= self.n_features:
            self.reason = "too_few_planar_sites"
            return
        self.graph = _profile_graph(tree, self.pitch)
        self.design = _center_scale(self.graph @ profile)
        self.reason = "available"

    def diagnostics(self):
        return dict(eligibility=self.reason, fit_features=self.n_features,
                    planar_sites=self.support, neighbor_gain=self.gain,
                    pitch=self.pitch, potential_fraction=self.strength)

    def fraction(self, visible):
        if self.design is None or len(visible) <= self.n_features:
            return 0.
        return self.strength

    def apply(self, data, anchor, mixed):
        """Mix before nonnegative clipping. 'mixed' is the two-channel estimate."""
        gamma = self.fraction(data.train)
        if not gamma:
            return mixed
        updated = _regional_update(self.design, self.graph, data.train, data.test,
                                   anchor.residual, anchor.predicted, mixed,
                                   use_visible=getattr(data, "local", True))
        return mixed + gamma*(updated - mixed)

    def detail_weight(self, visible, held):
        gamma = self.fraction(visible)
        if not gamma:
            return np.zeros(len(held))
        mass = self.graph[held, :][:, visible].sum(1).A1
        return gamma * np.sqrt(np.clip(mass, 0., 1.))
