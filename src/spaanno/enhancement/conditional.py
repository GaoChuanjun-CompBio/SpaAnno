"""Graph-specific fit-panel offsets and prediction weights for individual spots."""
from dataclasses import replace

import numpy as np
from scipy.spatial.distance import cdist

from .calibration import Estimate
from .context import _summaries
from .regional import RegionalField


class Context:
    """Precompute summaries from observed fit genes. No outer target values are used."""

    def __init__(self, counts, model):
        x = np.asarray(counts, dtype=float)
        self.depth = np.log(np.maximum(1., x.sum(1, keepdims=True)))
        self.summary = _summaries(x)
        self.region = RegionalField(x, model)
        self.mismatch = model.mismatch
        self.expression = self._offset(model.profile_graph)
        self.spatial = self._offset(model.spatial_graph)

    def _offset(self, graph):
        # Log of the geometric mean of the center and the geometric average
        # across its neighbors. A global factor is immaterial.
        h = .5*(self.depth + graph @ self.depth)
        return h - h.mean()

    def estimate(self, channel, data, projected, direct, offset=None):
        """Fit in adjusted units, invert before measuring channel disagreement."""
        if offset is None or self.mismatch == 0.:
            return channel.estimate(data, projected, direct)[0]
        mean = data.y.mean(0)
        exponent = .5*self.mismatch**2 * mean / np.maximum(mean + mean.mean(), 1.e-12)
        scale = np.exp(np.clip(offset * exponent, -1.2, 1.2))
        seen = scale[data.train]
        base = None if projected is None else projected/scale
        central = None if direct is None else direct/scale
        alt = replace(data, y=data.y / seen)
        fit = channel.estimate(alt, base, central, observed_scale=seen)[0]
        return Estimate(fit.predicted * scale[data.test], fit.residual * seen)

    def combine(self, data, first, second, *, block=256):
        """Local calibration of the extra spatial information.

        Compare approximate leave-one-out errors at visible positions. Borrow
        evidence across similar library profiles, regularized toward the whole
        section. A bounded matrix strip avoids forming a dense all-spot graph.
        """
        if block < 1:
            raise ValueError("The calibration block size must be positive.")
        y = data.y
        a = y - np.maximum(0., y-first.residual)
        b = y - np.maximum(0., y-second.residual)
        energy = np.sum(a*a+b*b, axis=0)
        weight = 1./np.sqrt(np.maximum(energy, .025*energy.mean()+1.e-10))
        delta = a-b
        signal = (a*delta) @ weight
        mass = (delta*delta) @ weight
        pooled = signal.sum() / max(mass.sum(), 1.e-12)
        prior = .25*mass.mean()
        i, j = data.train, data.test
        fraction = np.empty(len(j))
        x, v = self.depth[i], self.summary[i]
        for left in range(0, len(j), block):
            sl = slice(left, left+block)
            k = j[sl]
            distance = cdist(self.depth[k], x, "sqeuclidean")
            distance += cdist(self.summary[k], v, "sqeuclidean")
            w = np.exp(-distance)
            w /= np.maximum(w.sum(1, keepdims=True), 1.e-12)
            slope = (w @ signal + prior*pooled) / np.maximum(w @ mass + prior, 1.e-12)
            fraction[sl] = np.clip(slope, 0., 1.)
        value = first.predicted + fraction[:,None]*(second.predicted-first.predicted)
        value = self.region.apply(data, first, value)
        # Report the local coefficient before regional refinement. Even at full
        # regional strength its high-frequency contribution may be retained.
        return np.maximum(0., value), fraction
