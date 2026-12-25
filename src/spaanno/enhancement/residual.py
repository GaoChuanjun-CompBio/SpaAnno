"""Recovery from measured targets, restricted to the visible part of one section."""
from dataclasses import dataclass
import numpy as np
from scipy import sparse
from scipy.linalg import cho_factor, cho_solve
from scipy.spatial.distance import cdist
from scipy.spatial import cKDTree

from ..neighborhood import layout
from .lag import routes, visible_lag

ARMS = ("learned", "self", "spatial", "expression", "fixed50")


def _fixed(xy, train, test, k):
    """Inverse distance control. Split the last neighbour's mass across distance ties."""
    same = np.array_equal(train, test)
    count = min(k, len(train)-int(same))
    if count < 1:
        return sparse.csr_matrix((len(test), len(train)))
    rows = []
    block = max(1, min(256, 1_000_000 // len(train)))
    for start in range(0, len(test), block):
        d = cdist(xy[test[start:start+block]], xy[train])
        if same:
            d[d == 0.] = np.inf
        limit = np.partition(d, count-1, axis=1)[:, count-1:count]
        inside = d < limit*(1.-1.e-9)
        tie = (~inside) & (d <= limit*(1.+1.e-9))
        remaining = count-inside.sum(1, keepdims=True)
        keep = inside + tie*(remaining/np.maximum(1, tie.sum(1, keepdims=True)))
        weights = keep/d
        rows.append(sparse.csr_matrix(weights/weights.sum(1, keepdims=True)))
    return sparse.vstack(rows, format="csr")


def _support(xy, profile, train, test, geom, distances=None):
    """Continuous neighbourhood, with a weaker update across unobserved gaps.

    The outer distance of the first six hexagonal neighbours or the eight
    axial/diagonal neighbours of a square determines a *bandwidth*, not a
    hard cap. On irregular arrays use the eighth neighbour as a scale probe.
    """
    same = np.array_equal(train, test)
    if not len(train) or (same and len(train) == 1):
        return sparse.csr_matrix((len(test), len(train))), np.zeros((len(test),1))
    coordinates = xy[train]
    tree = cKDTree(coordinates)
    k = 6 if geom["shape"] == "hexagonal" else 8
    k = min(k, max(len(train)-1, 1))
    d = tree.query(xy[test], k=np.arange(1+int(same), k+int(same)+1))[0]
    spacing = geom["spacing"]
    width = np.maximum(spacing, .65*d[:, -1])
    attenuation = np.minimum(1., 1.5*spacing/d[:, :1])
    groups = tree.query_ball_point(xy[test], 3.*width*(1.+1.e-10), return_sorted=True)
    lengths = np.fromiter(map(len, groups), dtype=int, count=len(test))
    i = np.repeat(np.arange(len(test)), lengths)
    j = np.concatenate(groups).astype(np.intp)
    if same:
        use = i != j
        i, j = i[use], j[use]
    weight = np.empty(len(i))
    for start in range(0, len(i), 4096):
        sl = slice(start, start+4096)
        u, v = test[i[sl]], train[j[sl]]
        geo_delta = (xy[u]-xy[v])/width[i[sl],None]
        value = (np.sum((profile[u]-profile[v])**2,1)
                 if distances is None else distances[u, v])
        weight[sl] = np.exp(-.5*np.sum(geo_delta**2,1) - 10.*value)
    w = sparse.csr_matrix((weight, (i,j)), shape=(len(test),len(train)))
    z = w.sum(axis=1).A1
    if np.any(z <= 0):
        raise ArithmeticError("No local support for a nonempty section.")
    return (sparse.diags(1./z) @ w).tocsr(), attenuation


def _local_scale(err, visible_neighbors):
    """Shrink a gene's lag-regression slope toward a pooled slope and 1/2."""
    lag = visible_neighbors @ err
    num = (lag*err).sum(0)
    den = (lag*lag).sum(0)
    pooled = np.clip(num.sum()/max(den.sum(), 1.e-9), 0., 1.)
    by_gene = np.clip(num/np.maximum(den, 1.e-9), 0., 1.)
    return (.5+pooled+by_gene)/3.


def _features(counts):
    """Combine raw count power transforms and a partially depth-adjusted view."""
    x = np.asarray(counts, dtype=float)
    parts = []
    for z, scale in [(x**.75, 1.), (x/np.sqrt(np.maximum(x.sum(1,keepdims=True), 1.)), .25),
                     (np.sqrt(x), .65)]:
        centered = z - z.mean(0)
        trace = np.sum(centered**2)/len(x)
        parts.append(centered*np.sqrt(scale/max(trace, 1.e-10)))
    return np.column_stack(parts)


class _Ridge:
    """Predict visible training residuals and compute their leave-one-out errors.

    The response is centered on the training rows. Scaling the penalty by mean
    centered kernel energy keeps the regularization invariant to feature units.
    """
    def __init__(self, features, train, test, regularization=.75):
        q = features[train]
        center = q.mean(0)
        self.q = q-center
        self.test = features[test]-center
        self.n = len(train)
        self.direct = self.n <= features.shape[1]
        penalty = regularization*max(np.sum(self.q**2)/self.n, 1.e-12)
        if self.direct:
            cov = self.q@self.q.T
            cov.flat[::len(cov)+1] += penalty
            inverse = cho_solve(cho_factor(cov), np.eye(self.n))
            inverse -= inverse.mean(1, keepdims=True)
            self.coef = (self.test@self.q.T)@inverse
            self.press = inverse / np.maximum(np.diag(inverse)[:, None], 1.e-12)
        else:
            cov = self.q.T@self.q
            cov.flat[::len(cov)+1] += penalty
            self.coef = cho_solve(cho_factor(cov), self.q.T)
            leverage = 1./self.n + np.einsum("ij,ji->i", self.q, self.coef)
            self.denom = np.maximum(1.-leverage[:,None], 1.e-12)

    def apply(self, response):
        mean = response.mean(0)
        if self.direct:
            return self.coef@response + mean, self.press@response
        slopes = self.coef @ (response-mean)
        return self.test@slopes + mean, (response-mean-self.q@slopes)/self.denom


def _calibrate(ey, eb):
    # The pooled and gene-wise regressions are both estimated on visible
    # positions. The neutral reference multiplier is 1/2.
    num = np.sum(ey*eb, axis=0)
    den = np.sum(eb**2, axis=0)
    pooled = np.clip(num.sum()/max(den.sum(), 1.e-12), 0., 1.)
    local = np.clip(num/np.maximum(den, 1.e-12), 0., 1.)
    return (.5+pooled+local)/3.


def _reference_scale(ey, eb, mismatch):
    """Use a wider gene-specific range only for well-aligned reference panels."""
    conservative = _calibrate(ey, eb)
    if mismatch == 1.:
        return conservative
    num = (ey * eb).sum(axis=0)
    den = (eb * eb).sum(axis=0)
    shared = np.clip(num.sum() / max(den.sum(), 1.e-12), 0., 1.5)
    by_gene = np.clip(num / np.maximum(den, 1.e-12), 0., 1.5)
    relaxed = (.5 + shared + 2. * by_gene) / 4.
    return mismatch * conservative + (1. - mismatch) * relaxed


def _contribution(ey, graph, center):
    """Graph share for a downstream reconstruction, trained only on visible rows.

    Start with the reference multiplier for the dual graph. Then estimate the
    useful fraction of its update relative to the unpropagated fit, pooling an
    overall and a gene-specific slope. Recalibrate the blended reference later.
    """
    beta = _calibrate(ey, graph)
    y, step = ey - beta*center, beta*(graph-center)
    num, den = (y*step).sum(0), (step*step).sum(0)
    overall = np.clip(num.sum()/max(den.sum(), 1.e-12), 0., 1.)
    local = np.clip(num/np.maximum(den, 1.e-12), 0., 1.)
    return .5*(overall+local)


@dataclass
class FoldResult:
    prediction: np.ndarray
    degree: np.ndarray
    summary: dict
    comparison: dict


class Recovery:
    """Reusable feature design. Neither masked counts nor occupancy enter here."""
    def __init__(self, counts, coordinates, mapping=None, *, graph_arm="learned",
                 diffusion=True, propagate=True, contrast=True, adjust_depth=True,
                 extra_lag=True):
        x = np.asarray(counts, dtype=float)
        self.xy = np.asarray(coordinates, dtype=float)
        if (x.ndim != 2 or len(x) != len(coordinates) or np.any(x < 0)
                or not np.isfinite(x).all() or x.shape[1] == 0):
            raise ValueError("Invalid mapping features for residual fitting.")
        self.geom = layout(self.xy)
        self.features = _features(x)
        self.regularization = .75
        self.mismatch = 1. if mapping is None else mapping.mismatch
        self.routes = routes(mapping, graph_arm) if extra_lag else None
        if mapping is not None:
            from .context import design
            if len(mapping.load) != len(x):
                raise ValueError("Unaligned training panel and graph.")
            self.features, self.regularization = design(
                x, self.features, mapping, graph_arm, diffusion=diffusion, propagate=propagate,
                contrast=contrast, adjust_depth=adjust_depth
            )
        self.profile = np.sqrt(x/np.maximum(x.sum(1, keepdims=True), 1.e-12))

    def predict(self, visible, held, observation, projections, *, compare=False):
        """Observation contains only visible rows. Projection rows span this section."""
        train = np.asarray(visible, dtype=int)
        test = np.asarray(held, dtype=int)
        y = np.asarray(observation, dtype=float)
        name = tuple(projections)
        if not name or len(set(name)) != len(name):
            raise ValueError("Supply at least one reference baseline.")
        b = np.stack([np.asarray(projections[k], float) for k in name])
        if (not len(test) or np.intersect1d(train,test).size
                or len(np.unique(train)) != len(train) or len(np.unique(test)) != len(test)
                or np.min(np.r_[test, train]) < 0 or np.max(np.r_[test, train]) >= len(self.xy)):
            raise ValueError("Expected nonoverlapping, unique train and test rows.")
        if (b.ndim != 3 or b.shape[1] != len(self.xy) or y.shape != (len(train), b.shape[2])
                or not np.isfinite(b).all() or np.min(b) < 0 or not np.isfinite(y).all() or np.any(y < 0)):
            raise ValueError("Invalid or unaligned projection and observed expression.")
        base = b[0,test]
        if not len(train):
            return FoldResult(base.copy(), np.zeros(len(test), int), {"mode":"projection"}, {})
        neighbors, fade = _support(self.xy, self.profile, train, test, self.geom)
        degree = np.diff(neighbors.indptr)
        if len(train) < 3:
            result = np.maximum(0., base + fade*(neighbors@(y-b[0,train])))
            return FoldResult(result, degree, {"mode":"small_section"}, {})
        ridge = _Ridge(self.features, train, test, self.regularization)

        yh, ey = ridge.apply(y)
        bh, eb = map(np.stack, zip(*(ridge.apply(v[train]) for v in b), strict=True))
        visible_graph, _ = _support(self.xy, self.profile, train, train, self.geom)
        plain = name.index("self") if "self" in name else 0
        updates = b[:,test]-bh

        def calibrate(j, use_center=True):
            ratio = (_contribution(ey, eb[j], eb[plain]) if use_center and plain != j
                     else np.ones(y.shape[1]))
            field = ratio*eb[j]+(1.-ratio)*eb[plain]
            held = ratio*updates[j]+(1.-ratio)*updates[plain]
            beta = _reference_scale(ey, field, self.mismatch)
            return ratio, beta, yh+beta*held, ey-beta*field

        lag = visible_lag(self.routes, train, test)

        def local(v, e, graph=visible_graph, links=neighbors, atten=fade):
            eta = _local_scale(e, graph)
            coverage = atten + (1.-atten)*eta
            value = v + eta*coverage*(links@e)
            if lag is not None:
                value = value + lag.update(e, eta * (graph @ e))
            return np.maximum(0., value), eta

        share, beta, trend, err = calibrate(0)
        pred, eta = local(trend, err)
        info = dict(mode="residual", graph_share=float(share.mean()),
                    mean_scale=float(beta.mean()), mean_local=float(eta.mean()),
                    mean_attenuation=float(fade.mean()),
                    effective_neighbors=float(np.mean(1./neighbors.power(2).sum(1).A1)))
        ablation = {}
        if compare:
            ablation["reference_only"] = base
            physical, _ = _support(self.xy, np.zeros((len(self.xy),1)), train, test, self.geom)
            ablation["spatial_only"] = physical@y
            ablation["convex_blend"] = .5*(base+ablation["spatial_only"])
            ablation["no_reference"] = local(yh, ey)[0]
            ablation["no_local"] = np.maximum(0., trend)
            ablation["no_crossfit"] = np.maximum(0., base+neighbors@(y-b[0,train]))
            ablation["no_profile_gate"] = local(trend, err, links=physical)[0]
            ablation["no_extra_lag"] = np.maximum(0., trend+eta*(fade+(1.-fade)*eta)*(neighbors@err))
            for k in (5, 8):
                w, v = _fixed(self.xy, train, test, k), _fixed(self.xy, train, train, k)
                ablation["fixed"+str(k)] = local(trend, err, v, w, np.ones_like(fade))[0]
            for j, key in enumerate(name):
                _, _, a, e = calibrate(j, use_center=False)
                ablation["only_"+key] = local(a,e)[0]
                if j != 0 and j != plain:
                    _, _, a, e = calibrate(j)
                    ablation["replace_"+key] = local(a,e)[0]
        return FoldResult(pred, degree, info, ablation)
