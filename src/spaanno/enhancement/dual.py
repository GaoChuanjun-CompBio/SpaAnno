"""Nonnegative reference mapping with cross-fitted physical and expression graphs."""
from dataclasses import dataclass

import numpy as np
from scipy import sparse
from scipy.linalg import solve_triangular
from scipy.optimize import nnls

from . import accelerator
from scipy.spatial.distance import cdist

from ..neighborhood import local_graph, row_normalize


def _matrix(values):
    a = np.asarray(values, dtype=float)
    if a.ndim != 2 or not min(a.shape) or not np.isfinite(a).all() or np.min(a) < 0:
        raise ValueError("Expected a finite nonnegative count matrix.")
    return a


def _cell_load(query, reference):
    """Library size proxy using only fit genes, never measured cell occupancy."""
    scale = np.sqrt(reference).sum(axis=1).mean()
    return np.sqrt(query).sum(axis=1) / max(scale, 1.e-12)


def _coefficients(x, r, ridge=.05, *, backend="cpu", trace=None):
    """Depth-scaled nonnegative regression on individual reference cells."""
    if r.sum() == 0.:
        return np.full((len(x), len(r)), 1./len(r))
    w = 1. / np.sqrt(r.mean(0) + .2*r.mean())
    R = r*w
    gram = R@R.T
    penalty = ridge*np.trace(gram)/len(r)
    system = gram + penalty*np.eye(len(r))
    stats = [] if trace is None else trace
    if backend == "cpu" or np.any(gram.diagonal() == 0.):
        # Retain the original numerical path for degenerate reference rows,
        # including rows that become empty only in a cross-fitting fold.
        L = np.linalg.cholesky(system)
        rhs = solve_triangular(L, R @ (x*w).T, lower=True, check_finite=False).T
        design = np.ascontiguousarray(L.T)
        coef = np.stack([nnls(design, b, maxiter=20*len(r))[0] for b in rhs])
        stats.append("cpu" if backend == "cpu" else "cpu_empty_reference_row")
    else:
        rhs = (R @ (x*w).T).T.copy()
        coef = accelerator.solve_compatible(system, rhs, penalty, backend, stats)
    coef /= np.maximum(_cell_load(x, r)[:, None], .1)
    missing = coef.sum(1) <= 1.e-15
    coef[missing] = 1./len(r)
    return coef


def _channels(x, xy, k=8):
    """Hellinger neighbours of count profiles and a purely physical graph."""
    profile = np.sqrt(x/np.maximum(x.sum(1, keepdims=True), 1.e-12))
    space, geo = local_graph(xy, radius=2.25)
    k = min(k, len(x)-1)
    if k < 1:
        return space, sparse.eye(len(x), format="csr"), geo
    # Work in bounded blocks. Never pick a subset of a tied distance shell.
    chunks = []
    block = max(1, min(256, 1_000_000 // len(x)))
    for start in range(0, len(x), block):
        subset = profile[start:start+block]
        distances = cdist(subset, profile, metric="sqeuclidean")
        rows = np.arange(len(subset))
        distances[rows, start+rows] = np.inf
        last = np.partition(distances, k-1, axis=1)[:, k-1]
        i, j = np.nonzero(distances <= last[:, None] + 1.e-12)
        weights = np.exp(-3.*distances[i, j]/np.maximum(last[i], 1.e-10))
        chunks.append(sparse.csr_matrix((weights, (i,j)), shape=distances.shape))
    expr = row_normalize(sparse.vstack(chunks), identity=True)
    return space, expr, geo


def _components(x, r, xy, channels=None, *, backend="cpu", trace=None):
    coef = _coefficients(x, r, backend=backend, trace=trace)
    spatial, expression, geo = _channels(x, xy) if channels is None else channels
    scale = np.maximum(x.sum(1, keepdims=True), 1.)
    total = np.maximum(coef.sum(axis=1, keepdims=True), 1.e-12)
    a = total*(spatial @ (coef/total))
    b = scale*(expression @ (coef/scale))
    return np.stack([coef, a, b]), geo, spatial.diagonal() == 0.


def _density(x):
    """Fraction of nonzero fit entries, rescaled over the transition band."""
    return float(np.clip((np.count_nonzero(x) / x.size - .40) / .20, 0., 1.))


def _boundary_graph(x, spatial, density):
    """Downweight physical edges connecting dissimilar training profiles.

    Work on existing physical edges. A robust, section-level bandwidth avoids
    magnifying differences when profiles are almost identical.
    """
    profile = np.sqrt(x / np.maximum(x.sum(1, keepdims=True), 1.e-12))
    out = spatial.tocoo(copy=True)
    distances = np.zeros(out.nnz)
    batch = max(1, min(4096, 2_000_000 // x.shape[1]))
    for start in range(0, out.nnz, batch):
        sl = slice(start, start+batch)
        delta = profile[out.row[sl]] - profile[out.col[sl]]
        distances[sl] = .5 * np.sum(delta * delta, axis=1)
    has_neighbor = spatial.diagonal() == 0.
    if not has_neighbor.any():
        return spatial.copy()
    local = np.bincount(out.row, weights=out.data * distances, minlength=len(x))
    scale = max(1.e-8, float(np.median(local[has_neighbor])))
    out.data *= np.exp(-np.minimum(45., (.25 + 1.75*density) * distances/scale))
    return row_normalize(out, identity=True)


def _spatial_message(coef, spatial):
    """Partially normalize abundance before borrowing from nearby sites."""
    root = np.sqrt(np.maximum(coef.sum(1, keepdims=True), 1.e-10))
    return root * (spatial @ (coef / root))


def _diffuse(graph, values, steps):
    """First take one step, then allow an equal chance to stay or move."""
    state = graph @ values
    for _ in range(1, steps):
        state = .5 * (state + graph @ state)
    return state


def _multiscale(coef, spatial, boundary, blend):
    """Mix a boundary-sensitive first hop with slower physical diffusion."""
    fine = _spatial_message(coef, boundary)
    if blend <= 0.:
        return fine
    coarse = _diffuse(spatial, coef, 12)
    return (1.-blend) * fine + blend * coarse


def _temper_spatial(message, spatial):
    """Temper concentrated spatial coefficients while preserving local mass.

    An unavailable reference stays unavailable. Isolated sites pass through.
    The mapping gate is estimated on the untempered cross-fitted proxy.
    """
    total = message.sum(axis=1, keepdims=True)
    root = np.sqrt(message / np.maximum(total, 1.e-12))
    adjusted = total * (root / np.maximum(root.sum(axis=1, keepdims=True), 1.e-12))
    return np.where((spatial.diagonal() == 0.)[:, None], adjusted, message)


def _coherence(x, r, spatial):
    """Evidence for local spatial structure on the observed fitting panel.

    Regress centered site profiles on neighbor averages. Shrink each slope
    toward its section slope using one mean unit of predictor energy.
    For small sections reduce the influence of this diagnostic, keeping
    the cross-fitted gate as a prior equivalent to 16 linked sites.
    """
    live = spatial.diagonal() == 0.
    n = int(live.sum())
    if not n:
        return np.zeros(len(x))
    v = np.log1p(x / np.maximum(.1, _cell_load(x, r))[:, None])
    v -= v[live].mean(axis=0)
    h = spatial @ v
    dot = np.sum(h*v, axis=1)
    energy = np.sum(h*h, axis=1)
    pooled = np.clip(dot[live].sum() / max(energy[live].sum(), 1.e-10), 0., 1.)
    prior = energy[live].mean()
    local = np.clip((dot + pooled*prior) / np.maximum(energy+prior, 1.e-10), 0., 1.)
    return (1. - (n / (n+16.)) * (1.-local)) * live


def _shares(x, r, xy, informative, density, mismatch, *, backend="cpu", trace=None):
    """Cross-fit the two spatial terms with disjoint groups of training genes.

    The recovery context retains its own regularized weight. The mapping is
    allowed to give zero mass to the physical message. No evaluation genes or
    measured cell occupancies enter the regressions.
    """
    genes = x.shape[1]
    context = np.full(len(x), .25)
    alpha = np.zeros(len(x))
    if genes >= 8 and len(x) > 1:
        group = np.zeros(genes, dtype=int)
        group[np.argsort(-r.sum(0), kind="stable")] = np.arange(genes) % 4
        left, right = np.zeros((3, len(x))), np.zeros((3, len(x)))
        numer, denom = np.zeros(len(x)), np.zeros(len(x))
        for fold in range(4):
            train = group != fold
            a, b = x[:, train], r[:, train]
            size = np.maximum(_cell_load(a, b), 1.)
            y = x[:, ~train] / size[:, None]
            channels = _channels(a, xy)
            maps, _, _ = _components(a, b, xy, channels=channels, backend=backend, trace=trace)
            ref_out = r[:, ~train]
            raw, sp, ex = maps @ ref_out
            err = y - (.4*raw + .6*ex)
            diff = .6*(sp - ex)
            inverse = 1. / (np.abs(err - .5*diff) + .1)
            frequency = 1. / (y.mean(0, keepdims=True) + .1)
            for i, weight in enumerate((frequency*inverse, frequency, inverse)):
                left[i] += (err*diff*weight).sum(1)
                right[i] += (diff*diff*weight).sum(1)

            if density > 0.:
                spatial = _boundary_graph(a, channels[0], _density(a))
                step = _multiscale(maps[0], channels[0], spatial, _density(a)*mismatch)
                base = np.sqrt((.4*maps[0] + .6*maps[2]) @ ref_out)
                alt = np.sqrt((.4*maps[0] + .6*step) @ ref_out)
                truth = np.sqrt(y)
                weight = 1. / (np.abs(truth - .5*(base+alt)) + .1)
                numer += ((truth-base)*(alt-base)*weight).sum(1)
                denom += ((alt-base)**2*weight).sum(1)
        local = np.clip(left/np.maximum(right, 1.e-8), 0., 1.)
        pooled = np.clip(left.sum(1)/np.maximum(right.sum(1), 1.e-8), 0., 1.)
        prior = .5*(local.mean(0)+pooled.mean())
        context = .125+.5*prior
        robust = np.clip(numer/np.maximum(denom, 1.e-9), 0., 1.)
        alpha = (1.-density)*prior + density*(.25+.75*mismatch)*robust
    alpha[~informative] = 0.
    context[~informative] = 0.
    return alpha, context


def _intensity(x, r):
    """A bounded library adjustment from detection breadth and inverse Simpson diversity.

    The proxy is calculated from fit genes only. It is not a cell count or a
    direct measurement of capture efficiency.
    """
    def complexity(a):
        freq = a/np.maximum(a.sum(1, keepdims=True), 1.e-12)
        diversity = 1./np.maximum(np.sum(freq*freq, axis=1), 1./a.shape[1])
        return np.mean(diversity)*np.count_nonzero(a, axis=1).mean()
    ratio = complexity(x)/max(complexity(r), 1.e-12)
    return float(np.clip(_cell_load(x, r).mean()/max(1., ratio), .5, 1.25))


@dataclass
class Mapping:
    components: np.ndarray
    alpha: np.ndarray
    geometry: dict
    gap: float
    intensity: float
    spatial_graph: sparse.csr_matrix
    profile_graph: sparse.csr_matrix
    load: np.ndarray
    coordinates: np.ndarray
    breadth: np.ndarray
    context_alpha: np.ndarray | None = None
    boundary_graph: sparse.csr_matrix | None = None
    retention: float = .4
    amplitude: float = 1.
    density: float = 0.
    library_proxy: np.ndarray | None = None
    coherence: np.ndarray | None = None
    solver_path: tuple = ()

    @property
    def mismatch(self):
        return float(np.clip((self.gap - .15)/.15, 0., 1.))

    def context_weight(self, arm="learned"):
        """Physical context share, independent of the initial mapping gate."""
        if arm == "learned":
            context = self.alpha if self.context_alpha is None else self.context_alpha
            return .5 * context + .25 * (1. + self.mismatch)
        return np.full(len(self.alpha), {"spatial": 1., "expression": 0., "fixed50": .5}[arm])

    def exposure(self, arm="learned"):
        """Bounded, relative signal adjustment. No known occupancy enters.

        With similar pooled profiles, library size is more easily confounded
        with local cell density. Prefer a weak breadth adjustment in that case.
        """
        def deviation(z):
            if arm != "self":
                # No physical graph enters this relative exposure correction.
                z = self.profile_graph @ z
            v = (z - z.mean()) / max(z.std(), .25)
            return np.clip(v, -2., 2.)

        g = self.mismatch
        return 1. + .15 * (g * deviation(self.load) + .5 * (1. - g) * deviation(self.breadth))

    def scores(self, arm="learned", *, adjust_load=True):
        center, space, expression = self.components
        if arm == "self":
            raw = center
        else:
            weight = {"learned": self.alpha[:, None], "spatial": 1.,
                      "expression": 0., "fixed50": .5}[arm]
            raw = self.retention*center + (1.-self.retention)*(weight*space + (1.-weight)*expression)
        # Similar pooled panels require less intensity correction. Use only
        # the fitted genes and the mass of the selected mapping arm.
        amount = self.mismatch
        base = self.amplitude * raw * self.intensity**amount / np.maximum(raw.sum(axis=1, keepdims=True), 1.e-12)**(1.-amount)
        return base * self.exposure(arm)[:, None] if adjust_load else base

    def normalized(self):
        scores = self.scores()
        scale = scores.sum(axis=1)
        if np.any(scale <= 0.) or not np.isfinite(scores).all():
            raise ArithmeticError("Invalid mapping scale.")
        return scores/scale[:,None], scale


def fit(query, reference, coordinates, *, backend="auto"):
    """Fit one tissue section on a common panel. No target gene is required."""
    from .. import devices
    if backend == "auto":
        return devices.execute("auto", "mapping", lambda: fit(
            query, reference, coordinates, backend=devices.current()))[0]
    accelerator.check(backend)
    path = []
    x, r = _matrix(query), _matrix(reference)
    if x.shape[1] != r.shape[1] or len(coordinates) != len(x):
        raise ValueError("Input axes for reference mapping do not agree.")
    if not np.any(r > 0):
        raise ValueError("Reference cells have no expression on the fit panel.")
    space, expr, geo = _channels(x, coordinates)
    maps, _, nearby = _components(x, r, coordinates, channels=(space, expr, geo),
                                  backend=backend, trace=path)
    gap = .5*np.abs(x.sum(0)/max(x.sum(), 1.) - r.sum(0)/r.sum()).sum()
    g = float(np.clip((gap-.15)/.15, 0., 1.))
    density = _density(x)
    alpha, context = _shares(x, r, coordinates, nearby, density, g, backend=backend, trace=path)
    boundary = _boundary_graph(x, space, density)
    maps[1] = _multiscale(maps[0], space, boundary, density*g)
    maps[1] = _temper_spatial(maps[1], space)
    coherence = _coherence(x, r, space)
    alpha = alpha * coherence
    load = np.log(np.maximum(1., np.sqrt(x).sum(axis=1)))
    intensity = _intensity(x, r)
    # The same bounded correction, estimated from unsmoothed scores only,
    # applies to all projection arms including the center-only reference.
    mass = max(1., (maps[0].sum(1)**g).mean() * intensity**g)
    adjust = density*g*float(np.clip(2.*intensity-1., 0., 1.))
    amplitude = max(.4, mass**(-adjust))
    return Mapping(
        maps, alpha, geo, float(gap), intensity, space, expr, load,
        np.array(coordinates, dtype=float, copy=True),
        np.log1p(np.count_nonzero(x, axis=1)),
        context_alpha=context, boundary_graph=boundary, retention=.4-.3*density*g,
        amplitude=float(amplitude), density=density,
        library_proxy=np.maximum(.01, _cell_load(x, r)), coherence=coherence, solver_path=tuple(path)
    )
