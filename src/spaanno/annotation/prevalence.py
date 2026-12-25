"""External reference calibration when class counts may have been truncated.

Only class sizes in the input, before SpaAnno sampling, enter the automatic
choice. A repeated maximum is evidence of possible quotas, not proof.
"""
import numpy as np
from scipy import sparse

from .matched import proportions

MODES = ("auto", "frequency", "expression")


def choose_calibration(counts, mode="auto"):
    """The caller can override the automatic class-count check."""
    n = np.asarray(counts, dtype=float)
    if (n.ndim != 1 or len(n) < 2 or not np.isfinite(n).all()
            or np.any(n <= 0.) or not np.array_equal(n, np.floor(n))):
        raise ValueError("Expected positive reference cell counts by type.")
    if mode not in MODES:
        raise ValueError("reference_calibration must be auto, frequency or expression.")
    tied = int(np.count_nonzero(n == n.max()))
    # A tie in a tiny nonbalanced sample can easily be accidental.
    suspected = tied == len(n) or (tied >= 2 and n.max() >= 100)
    use = ("expression" if suspected else "frequency") if mode == "auto" else mode
    return {"requested": mode, "mode": use, "max_count": int(n.max()),
            "types_at_max": tied, "possible_sampling_quota": bool(suspected)}


def mean_profiles(reference, labels):
    """Mean raw molecule counts per annotated cell for each sorted class."""
    _, index, n = np.unique(np.asarray(labels), return_inverse=True, return_counts=True)
    index = index.ravel()
    if len(index) != reference.shape[0] or not len(index):
        raise ValueError("Class labels and cells do not match.")
    avg = sparse.csr_matrix((1. / n[index], (index, np.arange(len(index)))),
                            shape=(len(n), len(index)))
    mu = avg @ reference
    return mu.toarray() if sparse.issparse(mu) else np.asarray(mu)


def expression_calibration(p, mu, query):
    """Fit a bounded simplex adjustment to observed, unlabeled spot profiles.

    For each power and optional weak tail shrinkage, minimize paired absolute
    error between normalized observed and reconstructed count profiles. Pick
    the first candidate within one paired SE of the best mean. The tolerance
    is a regularizer, not a biological confidence interval.
    """
    p = np.asarray(p, dtype=float)
    mu = np.asarray(mu, dtype=float)
    if (p.ndim != 2 or mu.ndim != 2 or p.shape[1] != len(mu)
            or query.shape != (len(p), mu.shape[1]) or not len(p)
            or not np.isfinite(mu).all() or (mu < 0).any() or (mu.sum(1) <= 0).any()
            or not np.isfinite(p).all() or (p < 0).any() or (p.sum(1) <= 0).any()):
        raise ValueError("Invalid profiles for expression calibration.")
    grid = [(e, delta) for e in (1., 1.1, 1.2, 1.3, 1.4, 1.5) for delta in (0., .05)]

    def transform(part, power, delta):
        q = proportions(part ** power)
        if delta:
            # No subtraction or hard threshold. Preserve positive rare types.
            q = proportions(q * q / (q + delta / q.shape[1]))
        return q

    errors = np.empty((len(grid), len(p)), float)
    block = max(1, 1000000 // mu.shape[1])
    for start in range(0, len(p), block):
        ix = slice(start, start + block)
        observed = query[ix]
        observed = observed.toarray() if sparse.issparse(observed) else observed
        observed = np.asarray(observed, float)
        if (not np.isfinite(observed).all() or np.any(observed < 0)
                or np.any(observed.sum(1) <= 0)):
            raise ValueError("Calibration needs positive library sizes on the shared panel.")
        observed = proportions(observed)
        for i, spec in enumerate(grid):
            fitted = proportions(transform(p[ix], *spec) @ mu)
            errors[i, ix] = np.abs(observed - fitted).sum(1)
    mean = errors.mean(axis=1)
    paired = errors - errors[mean.argmin()]
    tolerance = paired.std(1, ddof=1) / np.sqrt(len(p)) if len(p) > 1 else np.zeros(len(grid))
    idx = int(np.flatnonzero(paired.mean(1) <= tolerance + 1.e-12)[0])
    power, delta = grid[idx]
    return transform(p, power, delta), dict(
        power=power, tail_parameter=delta, initial_profile_l1=float(mean[0]),
        selected_profile_l1=float(mean[idx]), profile_l1_min=float(mean.min()),
        paired_tolerance=float(tolerance[idx]))


def refine_prevalence(initial, mu, query):
    """Reallocate evidence across locations while preserving type means.

    Weighted reference profiles temper highly abundant markers. At each step
    update locations with a multiplicative expression ratio, then restore the
    type totals estimated on this query. A paired fit criterion selects among
    short runs, including zero. Labels from the target are never used.
    """
    from .evidence import correct
    starting = np.asarray(initial, float)
    profile = proportions(mu)
    weight = (starting.mean(0) @ profile + .1 / profile.shape[1]) ** -.5
    phi = proportions(profile * weight)
    mean = starting.mean(0)
    p = starting.copy()
    paths, errors, steps = [], [], []
    block = max(1, 1000000 // profile.shape[1])
    interval = (0, 5, 10, 20, 40)
    for step in range(interval[-1] + 1):
        fit = np.empty(len(p))
        proposal = np.empty_like(p)
        for offset in range(0, len(p), block):
            ix = slice(offset, offset + block)
            x = query[ix]
            x = x.toarray() if sparse.issparse(x) else np.asarray(x, float)
            obs = proportions(x * weight)
            predicted = proportions(p[ix] @ phi)
            if step in interval:
                fit[ix] = np.square(np.sqrt(predicted) - np.sqrt(obs)).sum(1)
            if step < interval[-1]:
                update = (obs / np.maximum(predicted, 1.e-12)) @ phi.T
                proposal[ix] = proportions(p[ix] * update)
        if step in interval:
            paths.append(p)
            errors.append(fit)
            steps.append(step)
        if step == interval[-1]:
            break
        unsupported = proposal.sum(1) < .5
        proposal[unsupported] = p[unsupported]
        if np.any((proposal.sum(0) == 0.) & (mean > 0.)):
            break
        try:
            p = correct(proposal, mean, 1.)
        except ValueError as exc:
            # A near-disconnected panel may lack a stable marginal projection.
            if "IPF did not reach" not in str(exc):
                raise
            break
    loss = np.stack(errors)
    paired = loss - loss[loss.mean(1).argmin()]
    se = paired.std(axis=1, ddof=1)/np.sqrt(len(p)) if len(p)>1 else np.zeros(len(loss))
    i = int(np.flatnonzero(paired.mean(1) <= se + 1.e-12)[0])
    selected = paths[i]
    return selected, dict(reallocation_steps=int(steps[i]), checked_steps=steps,
                          mean_change=float(np.max(np.abs(selected.mean(0)-mean))),
                          initial_profile_error=float(loss[0].mean()),
                          selected_profile_error=float(loss[i].mean()))
