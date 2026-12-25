"""Context-dependent prediction surfaces built from the fit gene panel alone."""
import numpy as np
from scipy.linalg import solve_triangular
from scipy.spatial.distance import cdist

from .context import _landmarks, _standard
from .residual import _features


def _kernel_center(gram):
    v = gram - gram.mean(0)
    v -= v.mean(1, keepdims=True)
    return v / max(np.diag(v).mean(), 1.e-12)


def _factor(cross, idx):
    """Landmark features for a positive semidefinite interaction."""
    core = cross[idx].copy()
    core = .5 * (core + core.T)
    core.flat[::len(core)+1] += 1.e-9 * max(np.mean(np.diag(core)), 1.)
    L = np.linalg.cholesky(core)
    x = solve_triangular(L, cross.T, lower=True, check_finite=False).T
    return _standard(x)


class ContextKernel:
    """Extend a linear trend by the similarity of local expression environments.

    For smaller sections store two exact Gram matrices. Larger sections
    use explicit features and at most 192 landmarks per nonlinear term.
    """
    def __init__(self, counts, model, plan, arm, *, maximum=192, exact_limit=1536):
        x = np.asarray(counts, dtype=float)
        self.small = len(x) <= exact_limit
        self.features = plan.features
        self.regularization = plan.regularization
        self.simple = self.features @ self.features.T if self.small else None
        self.extended = None
        mass = np.sum(self.features**2)/len(x)
        if arm == 'self':
            return
        if arm not in ('expression', 'expression_matched', 'learned', 'fixed50', 'spatial'):
            raise ValueError("Unknown local context.")
        F = _standard(_features(x))
        E = model.profile_graph
        S = model.spatial_graph
        location = model.coordinates
        if arm in ('expression', 'expression_matched'):
            S = E
            location = np.column_stack([x.sum(1), np.sqrt(x).sum(1)])
        if arm == 'spatial':
            E = S
        g = model.mismatch
        weight = .5 if arm == 'fixed50' else .75
        items = []
        def add_factor(arr, w):
            v = _standard(arr)
            items.append((w, v @ v.T if self.small else v))
        if not self.small:
            idx = _landmarks(location, min(maximum, len(location)))
        if g > 0.:
            # Two positions are similar if both their centers and contexts agree.
            patch = _standard((weight*S + (1.-weight)*E) @ F)
            if self.small:
                product = (F @ F.T) * (patch @ patch.T)
                items.append((.25*g, _kernel_center(product)))
            else:
                product = (F @ F[idx].T) * (patch @ patch[idx].T)
                items.append((.25*g, _factor(product, idx)))
        if g < 1.:
            # A heterogeneous expression neighborhood may indicate a boundary.
            variance = E @ (F*F) - (E @ F)**2
            add_factor(variance, .075*(1.-g))
            nearby = S @ F
            prototype = nearby if self.small else nearby[idx]
            affinity = np.exp(-1.5 * cdist(nearby, prototype, metric="sqeuclidean"))
            feature = _kernel_center(affinity) if self.small else _factor(affinity, idx)
            items.append((.025*(1.-g), feature))
        self.second_penalty = self.regularization * mass / max(mass + sum(w for w, _ in items), 1.e-12)
        if mass <= 1.e-12:
            # All locations have identical features. Do not use numerical variation.
            return
        if self.small:
            expanded = self.simple.copy()
            for w, v in items:
                expanded += w*v
            self.extended = expanded
        else:
            self.extended = np.column_stack([self.features]+[np.sqrt(w)*v for w, v in items])
