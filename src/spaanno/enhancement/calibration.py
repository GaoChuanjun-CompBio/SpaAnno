"""Calibration on visible targets. All external holdouts and buffers are excluded."""
from dataclasses import dataclass

import numpy as np
from scipy import sparse
from scipy.linalg import cho_factor, cho_solve

from .residual import _Ridge, _local_scale, _reference_scale, _contribution
from .lag import visible_lag


class Solver:
    """Kernel ridge operator, with row-deleted errors on the training set."""
    def __init__(self, representation, penalty, train, test, gram):
        self.n = len(train)
        self.explicit = None
        if not gram:
            self.explicit = _Ridge(representation, train, test, penalty)
            self.press = self.explicit.press if self.explicit.direct else None
            return
        sub = representation[np.ix_(train, train)]
        cross = representation[np.ix_(test, train)]
        cross -= sub.mean(0)
        sub -= sub.mean(0)
        sub -= sub.mean(1, keepdims=True)
        sub.flat[::self.n+1] += penalty * max(np.trace(sub)/self.n, 1.e-12)
        inv = cho_solve(cho_factor(sub), np.eye(self.n))
        inv -= inv.mean(1, keepdims=True)
        self.coefficients = cross @ inv
        self.press = inv / np.maximum(np.diag(inv)[:, None], 1.e-12)

    def apply(self, y):
        if self.explicit is not None:
            return self.explicit.apply(y)
        return self.coefficients @ y + y.mean(0), self.press @ y

    def _entry(self, i, j):
        if self.press is not None:
            return self.press[i, j]
        fit = self.explicit
        res = np.empty(len(i))
        for start in range(0, len(i), 1024):
            sel = slice(start, start+1024)
            a, b = i[sel], j[sel]
            hat = np.einsum("ij,ji->i", fit.q[a], fit.coef[:, b])
            res[sel] = ((a == b).astype(float) - 1./self.n - hat)/fit.denom[a, 0]
        return res

    def pair_operator(self, graph):
        """Apply the deletion of i and j for every visible edge i <- j.

        If R is the normalized residual operator and e=R y, the leave-pair-out
        error at j is (e_j - R_ji e_i)/(1 - R_ij R_ji). This identity applies
        to the linear operator at fixed feature, penalty and reference scales.
        It avoids using row i through the fitted trend of one of its neighbors
        when comparing two channels. No claim is made about refitting nonlinear
        shrinkage parameters for each pair.
        """
        coo = graph.tocoo()
        i, j = coo.row, coo.col
        if np.any(i == j):
            raise ValueError("The visible graph must not contain loops.")
        a, b = self._entry(i, j), self._entry(j, i)
        w = coo.data / np.maximum(1. - a*b, 1.e-6)
        mat = sparse.csr_matrix((w, (i,j)), shape=graph.shape)
        diag = np.bincount(i, weights=w*b, minlength=self.n)
        return mat - sparse.diags(diag)


@dataclass
class Estimate:
    predicted: np.ndarray
    residual: np.ndarray

    def combine(self, other, fraction):
        return Estimate(self.predicted + fraction*(other.predicted - self.predicted),
                        self.residual + fraction*(other.residual - self.residual))


def reference_trend(solver, y, projected, direct, train, test, mismatch):
    value, e = solver.apply(y)
    if projected is None:
        return Estimate(value, e)
    f, edge = solver.apply(projected[train])
    a, center = solver.apply(direct[train])
    share = _contribution(e, edge, center)
    error = share * edge + (1.-share) * center
    scale = _reference_scale(e, error, mismatch)
    shift = share*(projected[test] - f) + (1.-share)*(direct[test] - a)
    return Estimate(value + scale*shift, e - scale*error)


def calibrated(solver, plan, data, projected, direct):
    """Leave-one-out trend and edge-deleted diagnostic for the local adjustment."""
    train, test, y = data.train, data.test, data.y
    out = reference_trend(solver, y, projected, direct, train, test, plan.mismatch)
    if not data.local:
        return out
    e = out.residual
    beta = _local_scale(e, data.seen)
    use = data.fade + (1.-data.fade)*beta
    pred = out.predicted + beta * use * (data.links @ e)
    error = e - beta*(solver.pair_operator(data.seen) @ e)
    lag = visible_lag(plan.routes, train, test)
    if lag is not None:
        adjacent = lag.train_graph @ e
        num = np.sum(adjacent * e, axis=0)
        den = np.sum(adjacent**2, axis=0)
        pooled = np.clip(num.sum()/max(den.sum(), 1.e-10), 0., 1.25)
        specific = np.clip(num/np.maximum(den, 1.e-10), 0., 1.25)
        cap = .5*(pooled+specific)
        step = cap*adjacent
        left = np.sum(step*(e-beta*(data.seen @ e)), axis=0)
        amount = cap*np.clip(left/np.maximum(np.sum(step**2, axis=0), 1.e-10), 0., 1.)
        pred = pred + amount*lag.coverage*(lag.query_graph @ e)
        error = error - amount*(solver.pair_operator(lag.train_graph) @ e)
    return Estimate(pred, error)


def mixing(y, anchor, proposed):
    """Shared slope of the incremental prediction, estimated from visible rows.

    Residuals are computed after clipping the pseudo-predictions at zero.
    A stabilized inverse RMS weight reduces domination by abundant genes.
    The clipped slope minimizes the weighted quadratic interpolation loss.
    """
    a = y - np.maximum(0., y-anchor.residual)
    b = y - np.maximum(0., y-proposed.residual)
    magnitude = np.sum(a*a + b*b, axis=0)
    w = 1./np.sqrt(np.maximum(magnitude, .025*magnitude.mean() + 1.e-10))
    increment = a - b
    slope = (w @ np.sum(a * increment, axis=0)) / max(w @ np.sum(increment**2, axis=0), 1.e-12)
    return float(np.clip(slope, 0., 1.))
