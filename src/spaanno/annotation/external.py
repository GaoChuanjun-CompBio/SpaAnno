"""Select a reference fit from expression data alone."""
import numpy as np
import pandas as pd
import h5py
from .matching import choose_match
from .inputs import _strings, align
from .matched import calibrated_mixture, fit_components, marginal_gap, refine
from .reference import reference_prediction
from .matched import combine
from .prevalence import (choose_calibration, mean_profiles, expression_calibration,
                         refine_prevalence)


def optional_locations(path, section_key, rows):
    with h5py.File(path, "r") as f:
        if "obsm/spatial" not in f:
            return None, None
        xy = np.asarray(f["obsm/spatial"], dtype=float)
        if xy.shape != (rows, 2) or not np.isfinite(xy).all():
            raise ValueError("obsm['spatial'] should contain physical x,y coordinates.")
        section = _strings(f["obs"], section_key) if section_key in f["obs"] else None
    return xy, section


def panel(reference, query):
    # The gap is measured before class-dependent sampling, on counted genes.
    r, q, genes, sel, populations = align(reference, query, False, minimum=8, limit=1000)
    gap = marginal_gap(r, q)
    compatible = gap <= .15
    if not compatible:
        if sum(v >= 25 for v in populations.values()) >= 2:
            del r, q
            r, q, genes, sel, populations = align(reference, query, False)
        else:
            # Insufficient class support for the large-reference branch.
            compatible = True
    return r, q, genes, sel, populations, gap, compatible


def matched_features(r, q, labels):
    """Bound the feature dimension of the full covariance fit."""
    if r.shape[1] <= 3000:
        return r, q
    means = np.vstack([np.asarray(r[labels == c].mean(0)).ravel() for c in np.unique(labels)])
    ix = np.argsort(-means.var(0) / (means.mean(0)+.01), kind="stable")[:3000]
    idx = np.sort(ix)
    left, right = r[:, idx], q[:, idx]
    def pooled(a, part):
        extra = np.maximum(0., np.asarray(a.sum(1) - part.sum(1)))
        from scipy.sparse import hstack
        return hstack([part, extra], format="csr")
    return pooled(r, left), pooled(q, right)


def _component(r, q, genes, names, query, prior, gap, compatible, xy, sections,
               seed, reference_calibration, minimum_cells):
    """One original branch, with its own calibration and spatial refinement."""
    calibration = choose_calibration(prior, reference_calibration)
    by_expression = calibration["mode"] == "expression"
    if compatible:
        left, right = matched_features(r, q, names)
        a, b = left.toarray(), right.toarray()
        parts = fit_components(a, names, b, seed=seed)
        if by_expression:
            base = combine(parts, prior, power=1., strength=0.)
            power = 1.
        else:
            base, power = calibrated_mixture(parts, prior, a, names, b)
        info = dict(reference_fit="matched", model_features=int(left.shape[1]), sharpening=power)
    else:
        base, info = reference_prediction(r, names, genes, q, query.rows, prior, False,
                                          calibrate=not by_expression, minimum_cells=minimum_cells)
        info["reference_fit"] = "shifted"
    if by_expression:
        mu = mean_profiles(r, names)
        base, adjustment = expression_calibration(base, mu, q)
        base, reallocation = refine_prevalence(base, mu, q)
        calibration.update(reallocation)
        calibration.update(adjustment)
        info["sharpening"] = adjustment["power"]
    info["reference_calibration"] = calibration
    pred, geom = refine(base, xy, sections, matched=compatible)
    info.update(pooled_tv=gap, geometry=geom, selected_reference_cells=len(names), shared_genes=len(genes))
    return pred, info


def predict_external(reference, query, xy=None, sections=None, seed=123, *,
                     reference_calibration="auto", reference_matching="adaptive", backend="auto"):
    """Estimate cell fractions without access to query labels or anatomical identities.

    Both components, when used, predict on the same classes and gene panel.
    Explicit legacy mode keeps the original thresholds and type filters.
    """
    from .. import devices
    if not devices.active():
        (frame, info), report = devices.execute(backend, 'annotate', lambda: predict_external(
            reference, query, xy, sections, seed, reference_calibration=reference_calibration,
            reference_matching=reference_matching))
        info['execution'] = report
        return frame, info
    if backend not in ('auto', devices.current()):
        raise ValueError("Cannot switch devices inside a running annotation")
    if reference_matching not in ("adaptive", "legacy"):
        raise ValueError("Expected adaptive or legacy reference matching")
    if reference_matching == "legacy":
        r, q, genes, sel, populations, gap, compatible = panel(reference, query)
        weight = float(compatible)
        decision = {"rule": "legacy", "matched_weight": weight, "raw_gap": gap}
        minimum_cells = 25
    else:
        r, q, genes, sel, populations = align(reference, query, False, minimum=8, limit=1000)
        gap = marginal_gap(r, q)
        # Count support once, before matching. A reference type cannot disappear
        # solely because an unlabeled query changes the aggregate profile.
        prior = np.array(list(populations.values()), dtype=float)
        minimum_cells = 8 if np.min(prior) < 25 else 25
        weight, decision = choose_match(r[sel], reference.labels[sel], q, gap, prior)
    r = r[sel]
    names = reference.labels[sel]
    prior = np.asarray(list(populations.values()), float)
    factors = {}
    def component(compatible):
        pred, log = _component(r, q, genes, names, query, prior, gap, compatible, xy,
                               sections, seed, reference_calibration, minimum_cells)
        factors[log["reference_fit"]] = log
        return pred
    if weight >= 1. or weight <= 0.:
        pred = component(weight >= 1.)
        info = next(iter(factors.values()))
    else:
        matched = component(True)
        shifted = component(False)
        pred = weight * matched + (1. - weight) * shifted
        info = dict(reference_fit="blend", components=factors,
                    reference_calibration=choose_calibration(prior, reference_calibration),
                    geometry={k: v["geometry"] for k, v in factors.items()},
                    pooled_tv=gap, selected_reference_cells=len(sel), shared_genes=len(genes))
    info["reference_matching"] = dict(decision, requested=reference_matching,
                                      low_support_types=int(np.count_nonzero(prior < 25)))
    if (not np.isfinite(pred).all() or pred.min() < 0 or
            not np.allclose(pred.sum(axis=1), 1., rtol=0., atol=1.e-6)):
        raise ArithmeticError("Invalid estimated cell fractions")
    return pd.DataFrame(pred, index=query.rows, columns=list(populations)), info

