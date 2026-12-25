"""Compare bulk gene profiles after accounting for reference composition.

No query types, dataset identifiers, supervised endpoints, or neighboring samples
enter the matching decision. All inputs use the aligned, measured panel.
"""
import numpy as np
from scipy.linalg import solve_triangular
from scipy.optimize import nnls

from .matched import proportions
from .prevalence import mean_profiles


def _fit_system(mu, avg):
    # Weighted count fit in cell-type coordinates; the unknown overall amount
    # absorbs sample size and library depth. Mild shrinkage covers collinearity.
    scale = max(float(mu.mean()), 1.e-16)
    floor = max(.08 * scale, 1.e-8)
    w = (.5 * mu.mean(0) + .5 * avg * scale / max(float(avg.mean()), 1.e-8) + floor) ** -.5
    a = mu * w
    gram = a @ a.T
    penalty = max(1.e-14, np.trace(gram) * .001 / len(mu))
    return np.linalg.cholesky(gram + np.eye(len(mu)) * penalty), a, w


def _aggregate_fit(mu, avg):
    L, a, w = _fit_system(mu, avg)
    rhs = solve_triangular(L, a @ (w * avg), lower=True)
    return nnls(L.T, rhs, maxiter=50 * len(mu))[0]


def _residual_distance(mu, query):
    avg = np.asarray(query.sum(axis=0, dtype=np.float64)).ravel() / query.shape[0]
    fitted = _aggregate_fit(mu, avg) @ mu

    if fitted.sum() <= 0.:
        return 1.
    return float(.5 * np.abs(proportions(avg) - proportions(fitted)).sum())


def _matching_weight(gap, remaining):
    """Limit the correction and retain the close-reference matching region."""
    adjusted = .25 * gap + .75 * min(gap, remaining)
    direct = (.20 - gap) / .05
    corrected = (.20 - adjusted) / .10
    weight = np.clip(max(direct, corrected), 0., 1.)
    return float(adjusted), float(weight)


def choose_match(r, labels, q, gap, prior):
    """Choose once for this reference and query on a fixed class axis."""
    if not np.isfinite(gap) or not 0. <= gap <= 1. + 1.e-12:
        raise ValueError("Invalid reference distance")
    if r.shape[1] != q.shape[1] or len(labels) != r.shape[0]:
        raise ValueError("The reference and query must be aligned")
    info = dict(rule="pooled_composition", raw_gap=float(gap), residual_gap=None, adjusted_gap=None)
    if np.count_nonzero(prior >= 25) < 2:
        return 1., dict(info, matched_weight=1., reason="insufficient_type_support")
    # A residual correction cannot increase the original gap.
    if gap <= 0.15:
        return 1., dict(info, matched_weight=1., reason="already_compatible")
    mu = mean_profiles(r, labels)
    remaining = _residual_distance(mu, q)
    adjusted, weight = _matching_weight(gap, remaining)

    info.update(matched_weight=float(weight), residual_gap=remaining,
                adjusted_gap=float(adjusted), reason="composition_checked")
    return float(weight), info
