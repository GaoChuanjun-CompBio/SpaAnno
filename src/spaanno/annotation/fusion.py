"""Donor-balanced linear estimates and adaptive mixing for spatial transfer.

No target annotations or known query cell counts are needed. All decisions use
the same rules for every sample. Call with one query specimen at a time.
"""
from collections import Counter
from dataclasses import dataclass

import numpy as np
from scipy.linalg import cho_factor, cho_solve

from .finite_grid import donor_sizes


@dataclass(frozen=True)
class Estimates:
    heads: np.ndarray
    ridge: np.ndarray
    sizes: dict
    support: np.ndarray
    penalty: float


def _simplex(x):
    x = np.maximum(0., np.asarray(x, dtype=float))
    if not np.isfinite(x).all():
        raise ArithmeticError("Non-finite component of a composition estimate.")
    total = x.sum(axis=-1, keepdims=True)
    return np.divide(x, total, out=np.full_like(x, 1. / x.shape[-1]), where=total > 1.e-10)


def _root_profile(x):
    x = np.asarray(x, dtype=float)
    depth = x.sum(axis=1, keepdims=True)
    if not np.isfinite(x).all() or np.any(x < 0.) or np.any(depth <= 0.):
        raise ValueError("Expected finite, non-negative counts with positive library sizes.")
    return np.sqrt(x / depth)


def ridge_fit(blocks, query):
    """Fit on four training origins, equalizing total weight across donors.

    Use a fractional power of target proportions and the smaller of the
    observation-space and feature-space linear systems.
    """
    xs, ys, weights = [], [], []
    for donor in sorted(blocks):
        frames = blocks[donor]
        n = sum(len(x) for x, _, _, _ in frames)
        if n == 0:
            raise ValueError("No valid training rows for one of the spatial donors.")
        weights.append(np.full(n, 1. / n))
        for x, _, y, _ in frames:
            xs.append(x)
            ys.append(y)
    X = _root_profile(np.vstack(xs))
    Q = _root_profile(query)
    Y = np.asarray(np.vstack(ys), dtype=float)
    if not np.isfinite(Y).all() or np.any(Y < 0.) or not np.allclose(Y.sum(1), 1., atol=1.e-6):
        raise ValueError("Donor composition rows must be probability vectors.")
    Y = Y ** .65
    scale = X.std(0)
    scale = np.maximum(scale, max(.05 * scale.mean(), 1.e-10))
    loc = X.mean(0)
    X, Q = (X - loc) / scale, (Q - loc) / scale
    w = np.concatenate(weights)
    w /= w.mean()
    mx, my = w @ X / len(X), w @ Y / len(Y)
    a = np.sqrt(w[:, None])
    X, Y, Q = (X - mx) * a, (Y - my) * a, Q - mx
    dual = X.shape[0] <= X.shape[1]
    gram = X @ X.T if dual else X.T @ X
    alpha = max(.5 * np.trace(gram) / len(X), 1.e-12)
    gram.flat[::len(gram) + 1] += alpha
    sol = cho_solve(cho_factor(gram), Y if dual else X.T @ Y)
    pred = Q @ (X.T @ sol if dual else sol) + my
    return _simplex(np.maximum(pred, 0.) ** (1. / .65)), float(alpha)


def parts(blocks, query, heads):
    """Use observed query depth only as a bounded proxy for local support."""
    ridge, penalty = ridge_fit(blocks, query)
    sizes = {k: donor_sizes(Counter(map(int, obs[0][3]))) for k, obs in blocks.items()}
    typical = np.median([v for z in sizes.values() for v in z])
    depth = np.asarray(query, float).sum(axis=1, keepdims=True)
    estimated = typical * np.clip(np.sqrt(depth / np.median(depth)), .5, 2.)
    return Estimates(np.asarray(heads, float), ridge, sizes, estimated, penalty)


def reference_weights(heads, reference, n_donors):
    """Reduce trust when the reference disagrees with otherwise similar views."""
    center = heads.mean(0)
    dispersion = heads.std(0).mean(0)
    disagreement = np.abs(reference - center).mean(0)
    spread = dispersion / (disagreement + dispersion + 1.e-12)
    weight = np.minimum(.35, .875 * spread / np.sqrt(1. + n_donors / 15.))
    ratio = (center.mean(0) + 1.e-6) / (reference.mean(0) + 1.e-6)
    attenuation = np.minimum(np.sqrt(ratio), 1.)
    return weight, attenuation


def predict(estimates, reference, *, use_reference=True, use_ridge=True, soften=True,
            fixed_reference=None, fixed_ridge=None, attenuate=True,
            pooling="adaptive", guard_regression=True, min_dense_weight=.10):
    """Default model and matched component removals for reproducibility."""
    heads, ridge = estimates.heads, estimates.ridge
    center = heads.mean(0)
    if use_reference:
        ref = np.asarray(reference, float)
        if ref.shape != center.shape or np.any(ref < 0.) or not np.isfinite(ref).all():
            raise ValueError("Invalid external composition estimates.")
        w, cap = reference_weights(heads, ref, len(estimates.sizes))
        if fixed_reference is not None:
            if not 0. <= fixed_reference <= .35:
                raise ValueError("Fixed reference weight must be in [0, 0.35].")
            w[:] = fixed_reference
        if not attenuate:
            cap[:] = 1.
    else:
        ref, w, cap = np.zeros_like(center), np.zeros(center.shape[1]), np.ones(center.shape[1])
    if use_ridge:
        sd = heads.std(0).mean(0)
        gap = np.abs(ridge - center).mean(0)
        r = np.minimum(.25, .75 * sd / (sd + gap + 1.e-12))
        if fixed_ridge is not None:
            if not 0. <= fixed_ridge <= .25:
                raise ValueError("Fixed ridge weight must be in [0, 0.25].")
            r[:] = fixed_ridge
    else:
        r = np.zeros(center.shape[1])
    # The regressor may contribute high peaks unsupported by any neural view.
    # Bound only its positive departures in the low-support pool.
    if not 0. <= min_dense_weight <= .25 or pooling not in {"adaptive", "root", "linear"}:
        raise ValueError("Invalid dense minimum weight or pooling mode.")
    if not len(estimates.sizes):
        raise ValueError("Training grid sizes are required.")
    typical = float(np.median(list(estimates.sizes.values())))
    if not np.isfinite(typical) or typical <= 0.:
        raise ValueError("Invalid training grid support.")
    if not np.isfinite(heads).all() or np.any(heads < 0.):
        raise ValueError("Invalid transferred predictions.")
    if not use_ridge:
        ridge = np.zeros_like(center)
    if ridge.shape != center.shape or not np.isfinite(ridge).all() or np.any(ridge < 0.):
        raise ValueError("Invalid donor regression prediction.")
    bound = np.minimum(ridge, center + .5 * (center + heads.std(0))) if guard_regression else ridge
    auxiliary = ref * cap
    sparse_pool = _simplex(((1. - r - w) * np.sqrt(center)
                            + r * np.sqrt(bound) + w * np.sqrt(auxiliary)) ** 2)
    # At 5% prevalence one to two cells span the transition between regimes.
    # This is estimated solely from the training grids, never from query labels.
    density = float(np.clip(.05 * typical - 1., 0., 1.))
    if pooling != "adaptive":
        density = float(pooling == "linear")
    rd = np.maximum(r, min_dense_weight) if use_ridge and fixed_ridge is None else r
    wd = np.maximum(w, min_dense_weight) if use_reference and fixed_reference is None else w
    dense_pool = _simplex((1. - rd - wd) * center + rd * ridge + wd * auxiliary)
    mixed = (1. - density) * sparse_pool + density * dense_pool
    if soften:
        # A small signal retains at least 15% of its mass before renormalization.
        support = 1. - np.exp(-mixed * estimates.support / .15)
        mixed = _simplex(mixed * (.15 + .85 * support))
    info = {
        "ridge_alpha": estimates.penalty,
        "spatial_training_donors": len(estimates.sizes),
        "donor_ridge_weight_by_column": r.tolist(),
        "reference_weight_by_column": w.tolist(),
        "reference_attenuation_by_column": cap.tolist(),
        "median_grid_support_proxy": float(np.median(estimates.support)),
        "typical_training_grid_size": typical,
        "dense_pool_fraction": density,
        "dense_donor_ridge_weight_by_column": rd.tolist(),
        "dense_reference_weight_by_column": wd.tolist(),
        "pooling": pooling,
        "limit_regression_in_root_pool": bool(guard_regression),
        "soft_low_support_adjustment": soften,
    }
    return mixed, info
