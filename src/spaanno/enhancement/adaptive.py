"""A data-adaptive spatial increment beyond an expression-based reconstruction."""
from dataclasses import dataclass

import numpy as np

from .calibration import Estimate, Solver, calibrated, mixing
from .residual import Recovery as Trend, _support, FoldResult
from .patches import ContextKernel
from .conditional import Context
from .context import _standard
from .dual import _diffuse


@dataclass
class Visible:
    train: np.ndarray
    test: np.ndarray
    y: np.ndarray
    links: object
    fade: np.ndarray
    seen: object
    local: bool

    @property
    def degree(self):
        return np.diff(self.links.indptr)

    @property
    def reliability(self):
        average = self.y.mean(0)
        return average / np.maximum(average + .3*average.mean(), 1.e-12)


def observed(plan, visible, held, observation, *, local=True):
    i, j = np.asarray(visible, dtype=int), np.asarray(held, dtype=int)
    y = np.asarray(observation, float)
    if (i.ndim != 1 or j.ndim != 1 or not len(j) or np.intersect1d(i, j).size
            or len(np.unique(i)) != len(i) or len(np.unique(j)) != len(j)
            or np.min(np.r_[i, j]) < 0 or np.max(np.r_[i, j]) >= len(plan.xy)):
        raise ValueError("Expected distinct, nonoverlapping visible and query indices.")
    if y.ndim != 2 or len(y) != len(i) or not y.shape[1] or not np.isfinite(y).all() or (y < 0.).any():
        raise ValueError("Invalid visible response.")
    dist = getattr(plan, '_squared_profile', None)
    links, fade = _support(plan.xy, plan.profile, i, j, plan.geom, dist)
    seen = _support(plan.xy, plan.profile, i, i, plan.geom, dist)[0] if len(i) >= 3 else None
    return Visible(i, j, y, links, fade, seen, local)


class Channel:
    """Predict using the center features and their graph-conditioned interactions."""
    def __init__(self, counts, coordinates, mapping, arm, *, patch_arm=None,
                 include_interactions=True, include_lag=True):
        self.arm = arm
        self.plan = Trend(counts, coordinates, mapping, graph_arm=arm, extra_lag=include_lag)
        use = patch_arm if patch_arm is not None else arm
        self.kernel = ContextKernel(counts, mapping, self.plan, use if include_interactions else 'self')
        # Interaction and log-count channels use only the observed fitting panel.
        # Both recovery paths have identical dimensions and calibration rules.
        x = np.asarray(counts, dtype=float)
        load = mapping.library_proxy
        if load is None:
            load = np.maximum(.01, np.sqrt(x).sum(1))
        unit = (load[:, None] / max(load.mean(), 1.e-12)
                * np.sqrt(np.maximum(1., x.sum(1)).mean() / x.shape[1]))
        basis = _standard(np.log1p(x / unit))
        # Supply both paths with a comparable neighborhood summary. A
        # physical boundary correction belongs only to the physical path.
        graph = mapping.profile_graph
        if arm == 'learned':
            graph = mapping.boundary_graph
            if graph is None:
                graph = mapping.spatial_graph
        log_profile = _standard(np.log1p(x / np.maximum(.01, load)[:, None]))
        context = _standard(_diffuse(graph, log_profile, 4))
        k = self.kernel
        if k.small:
            original = k.simple if k.extended is None else k.extended
            energy = max(float(np.diag(original).mean()), 1.e-12)
            self.adjusted = (.8*(original/energy) + .2*(basis @ basis.T)
                             + .15*(context @ context.T))
        else:
            original = k.features if k.extended is None else k.extended
            energy = max(float(np.sum(original*original)/len(original)), 1.e-12)
            self.adjusted = np.column_stack([np.sqrt(.8/energy)*original,
                                             np.sqrt(.2)*basis,
                                             np.sqrt(.15)*context])

    def estimate(self, data, projected, direct, *, observed_scale=None):
        """Select regularization by visible, approximate row-deleted errors.

        No held-site response is required. Nonlinear response scalings and
        fitted shrinkage terms are shared across the internal diagnostics.
        """
        def solve(design, penalty):
            bank = getattr(self, '_bank', None)
            factory = bank.make if bank is not None else Solver
            op = factory(design, penalty, data.train, data.test, self.kernel.small)
            return calibrated(op, self.plan, data, projected, direct)

        def fuse(first, second):
            a = np.minimum(data.y, first.residual)
            b = np.minimum(data.y, second.residual)
            if observed_scale is not None:
                a = a*observed_scale
                b = b*observed_scale
            diff = a-b
            slope = np.sum(a*diff) / max(float(np.sum(diff*diff)), 1.e-12)
            return first.combine(second, float(np.clip(slope, 0., 1.)))

        k = self.kernel
        basic = solve(k.simple if k.small else k.features, k.regularization)
        base = basic
        if k.extended is not None:
            added = solve(k.extended, k.second_penalty)
            base = basic.combine(added, data.reliability)
        lighter = solve(self.adjusted, k.regularization/3.)
        stronger = solve(self.adjusted, k.regularization*3.)
        return fuse(base, fuse(lighter, stronger)), basic


def finalize(data, anchor, candidate, fraction=None):
    if fraction is None:
        fraction = mixing(data.y, anchor, candidate)
    return np.maximum(0., anchor.combine(candidate, fraction).predicted), fraction


class Recovery:
    """Single-section predictor using only observed target values.

    Every measured fold estimates an increment on top of the expression graph.
    Ordinary distance-based residual correction is identical in procedure for
    the two paths. A region-scale field is available when fit profiles have
    local structure and two-dimensional support, with enough visible samples.
    """
    def __init__(self, counts, coordinates, mapping, *, backend=None, expected_folds=None,
                 repeat_masks=False):
        from .. import devices
        if backend is None:
            backend = devices.current()
            if not devices.active():
                backend = next((b for b in getattr(mapping, 'solver_path', ())
                                if b in ('directml','cuda')), 'cpu')
        if backend == 'auto':
            backend = devices.inspect_devices()['auto']
        if backend not in ('cpu', 'fast-cpu', 'cuda', 'directml'):
            raise ValueError("Invalid recovery backend")
        self.backend = backend
        self.stats = {}
        self.conditions = Context(counts, mapping)
        self.physical = Channel(counts, coordinates, mapping, 'learned')
        self.anchor = Channel(counts, coordinates, mapping, 'expression_matched')
        if backend in ('directml', 'cuda'):
            from .gpu_solver import Bank
            bank = Bank(backend, expected_folds, repeat_masks=repeat_masks)
            self.physical._bank = self.anchor._bank = bank
            self.stats = bank.stats
            if len(counts) <= 2048:
                from scipy.spatial.distance import cdist
                p = self.physical.plan.profile
                self.physical.plan._squared_profile = cdist(p, p, metric='sqeuclidean')

    def predict(self, visible, held, observation, projections):
        data = observed(self.physical.plan, visible, held, observation)
        i, j, y = data.train, data.test, data.y
        names = ('learned', 'self')
        for k in names:
            if k not in projections:
                raise ValueError("Need learned and self reference projections.")
            p = projections[k]
            if (p.shape != (len(self.physical.plan.xy),y.shape[1]) or not np.isfinite(p).all()
                    or (p < 0.).any()):
                raise ValueError("Incompatible reference projections.")
        if len(i) < 3:
            return self.physical.plan.predict(i, j, y, {'learned': projections['learned']})
        plain = projections['self']
        common = projections['learned']
        c = self.conditions
        region = c.region.fraction(i)
        requested = data
        if region and len(i)+len(j) < len(self.physical.plan.xy):
            # The smoother must not depend on the order or size of a request.
            # Include unrequested, unobserved positions as latent predictions.
            # No additional response values are read.
            all_hidden = np.setdiff1d(np.arange(len(self.physical.plan.xy)), i)
            data = observed(self.physical.plan, i, all_hidden, y)
        expr = c.estimate(self.anchor, data, common, plain, c.expression)
        dual = c.estimate(self.physical, data, common, plain, c.spatial)
        result, share = c.combine(data, expr, dual)
        if data is not requested:
            take = np.searchsorted(data.test, j)
            result, share = result[take], share[take]
            data = requested
        detail = c.region.detail_weight(i, j)
        return FoldResult(
            result, data.degree,
            dict(mode='conditional_residual', dual_fraction=float(share.mean()),
                 regional_fraction=region, mean_detail_weight=float(detail.mean()),
                 min_dual_fraction=float(share.min()), max_dual_fraction=float(share.max()),
                 mean_interaction_fraction=float(data.reliability.mean()),
                 mean_attenuation=float(data.fade.mean()),
                 effective_neighbors=float(np.mean(1./data.links.power(2).sum(1).A1))),
            {'dual_fraction_by_spot':share, 'regional_fraction':region,
             'detail_weight_by_spot':detail},
        )
