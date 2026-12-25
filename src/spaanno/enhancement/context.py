"""Section-level graph features for a calibrated recovery on a measured panel."""
import numpy as np
from scipy import sparse
from scipy.linalg import solve_triangular

from ..neighborhood import local_graph, weighted_graph


def _standard(x):
    a = x - x.mean(0)
    energy = np.sum(a*a) / len(a)
    return a / np.sqrt(max(energy, 1.e-12))


def _summaries(x):
    total = np.maximum(x.sum(1, keepdims=True), 1.)
    q = x / total
    parts = [np.log(total), np.sqrt(x).sum(1, keepdims=True),
             (x > 0).sum(1, keepdims=True),
             1. / np.maximum(np.sum(q*q, axis=1, keepdims=True), 1.e-10),
             np.sqrt(q).sum(1, keepdims=True)]
    return _standard(np.hstack([_standard(z) for z in parts]))


def _landmarks(xy, maximum):
    """Farthest-first coverage of occupied positions, with a fixed coordinate tie break."""
    order = np.lexsort((xy[:, 1], xy[:, 0]))
    q = xy[order]
    selected = []
    closest = np.full(len(q), np.inf)
    u = np.argmax(np.sum((q-q.mean(0))**2, axis=1))
    for _ in range(min(len(q), maximum)):
        selected.append(u)
        closest = np.minimum(closest, np.sum((q-q[u])**2, axis=1))
        closest[u] = -1.
        u = np.argmax(closest)
    return order[selected]


def _basis(graph, xy, interaction=None, exact_limit=1536, maximum=192):
    """Graph diffusion features or their Nyström factors on large sections.

    A pair shares context when its two-step walks overlap. Modulating this
    covariance by feature inner products fits local deviations of slopes.
    Without modulation the effect estimates a spatially varying intercept.
    """
    n = len(xy)
    if n < 2:
        return np.zeros((n, 1))
    lazy = .5*(graph + sparse.eye(n, format="csr"))
    walks = (lazy @ lazy).tocsr()
    norm = np.sqrt(walks.power(2).sum(1).A1)
    walks = (sparse.diags(1./np.maximum(norm, 1.e-12)) @ walks).tocsr()
    if n <= exact_limit and interaction is None:
        return _standard(walks.toarray())
    idx = np.arange(n) if n <= exact_limit else _landmarks(xy, maximum)
    cross = (walks @ walks[idx].T).toarray()
    if interaction is not None:
        cross *= interaction @ interaction[idx].T
    core = cross[idx].copy()
    core.flat[::len(core)+1] += 1.e-10 * max(np.mean(np.diag(core)), 1.)
    chol = np.linalg.cholesky(core)
    if n <= exact_limit:
        return _standard(chol)
    return _standard(solve_triangular(chol, cross.T, lower=True, check_finite=False).T)


def design(x, base, mapping, arm="learned", *, diffusion=True, propagate=True,
           contrast=True, adjust_depth=True):
    """Current section's fit-panel features, never target-gene measurements.

    For the capacity control 'expression_matched', the expression graph also
    replaces spatial diffusion and local contrasts. 'expression' drops diffusion.
    """
    if arm not in ("self", "expression", "expression_matched", "spatial", "fixed50", "learned"):
        raise ValueError("Unknown graph variant.")
    substitute = arm == "expression_matched"
    if substitute:
        arm = "expression"
    expr = mapping.profile_graph
    use_spatial = arm not in ("expression", "self")
    total_depth = np.maximum(x.sum(1, keepdims=True), 1.)
    if use_spatial:
        channel = weighted_graph(mapping.spatial_graph, x / total_depth, .35)
    elif arm == "expression":
        channel = expr
    else:
        channel = None
    active = propagate and arm != "self"
    if active:
        weight = mapping.context_weight(arm)[:, None]
        # When the aggregated panels align, reserve physical information for
        # the diffusion and the final innovation, avoiding repeated smoothing.
        if arm == "learned":
            weight = weight * mapping.mismatch
        if arm in ("learned", "fixed50"):
            mix = mapping.mismatch if arm == "learned" else .5
            offset_graph = mix * channel + (1. - mix) * expr
        else:
            offset_graph = channel

    def propagate_once(z):
        if not active:
            return z
        if arm == "spatial":
            return .75 * z + .25 * (channel @ z)
        if arm == "expression":
            return .75 * z + .25 * (expr @ z)
        return .75 * z + .25 * (weight * (channel @ z) + (1.-weight) * (expr @ z))

    trend = propagate_once(base)
    parts = [np.sqrt(.75 if adjust_depth else 1.) * _standard(trend)]
    if adjust_depth:
        # Lagged depth offsets avoid interpreting all library variation as biology.
        log_depth = np.log(total_depth)
        offset = log_depth - offset_graph @ log_depth if active else 0.
        scaled = (x ** .75) * np.exp(-.25 * np.clip(offset, -1., 1.))
        parts.append(.5 * _standard(propagate_once(scaled)))
    parts.append(np.sqrt(.15) * _summaries(x))
    energy = 1.15
    if contrast and active:
        # Weak high-pass component retains changes across local boundaries.
        parts.append(np.sqrt(.0125) * _standard(trend - offset_graph @ trend))
        energy += .0125
    if diffusion and (use_spatial or substitute):
        strength = .05
        gamma = mapping.mismatch
        xy = mapping.coordinates
        if substitute:
            # Deterministic input-only two-dimensional landmark proxies when
            # a large expression-only control needs a low-rank approximation.
            xy = np.column_stack([total_depth[:, 0], np.sqrt(x).sum(1)])
        if gamma < 1.:
            broad = expr if substitute else local_graph(xy, 4.)[0]
            mass = strength * (1. - gamma)
            if arm in ("learned", "fixed50"):
                proxy = np.column_stack([total_depth[:, 0], np.sqrt(x).sum(1)])
                parts.append(np.sqrt(.5 * mass) * _basis(expr, proxy))
                mass *= .5
            parts.append(np.sqrt(mass) * _basis(broad, xy))
        if gamma > 0.:
            parts.append(np.sqrt(strength * gamma) * _basis(channel, xy, _standard(base)))
        energy += strength
    # More shrinkage on very small sections with many fit genes per spot.
    penalty = .75 * np.clip(x.shape[1] / len(x), 1., 2.) / energy
    return np.hstack(parts), float(penalty)
