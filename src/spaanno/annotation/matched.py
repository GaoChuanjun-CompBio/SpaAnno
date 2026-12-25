"""Reference mixtures when pseudo-bulk reference and target are concordant."""
import numpy as np
import torch
from scipy import sparse
from scipy.linalg import solve_triangular
from scipy.optimize import nnls
from torch import nn

from .evidence import correct
from ..neighborhood import local_graph, weighted_graph


def proportions(a):
    x = np.maximum(np.asarray(a), 0.)
    return x / np.maximum(x.sum(axis=-1, keepdims=True), 1.e-30)


def marginal_gap(reference, query):
    """Total variation of pooled, unlabeled count profiles. No outcome data."""
    left, right = [np.asarray(x.sum(axis=0, dtype=np.float64)).ravel() for x in (reference, query)]
    return float(.5 * np.abs(proportions(left) - proportions(right)).sum())


def _gram_fit(gram, proj, shrinkage):
    """Small nonnegative regression in cell-type coordinates."""
    gram = (gram + gram.T) * .5
    penalty = max(1.e-16, np.mean(gram.diagonal()) * (shrinkage + 1.e-8))
    eye = np.eye(len(gram))
    L = np.linalg.cholesky(gram + penalty * eye)
    rhs = solve_triangular(L, proj.T, lower=True, check_finite=False).T
    fit = np.stack([nnls(L.T, y, maxiter=max(50, len(L) * 20))[0] for y in rhs])
    empty = fit.sum(1) == 0
    fit[empty] = 1.
    return proportions(fit)


def profile_regression(reference, labels, query, variance=False, covariance=.30):
    """Use within-type variability to reduce redundant marker evidence.

    If cells are fewer than genes, compute the same Gram matrix using Woodbury.
    The two fits differ in the diagonal noise estimate and regularization.
    """
    r = proportions(np.asarray(reference, dtype=np.float64))
    q = np.asarray(query, dtype=np.float64)
    types, code = np.unique(labels, return_inverse=True)
    centroids = np.stack([r[code == k].mean(0) for k in range(len(types))])
    delta = r - centroids[code]
    if variance:
        v = delta.var(0)
        scale = v + max(.05 * v.mean(), 1.e-15)
    else:
        scale = r.mean(0) + max(.1 * r.mean(), 1.e-15)
    w = 1. / np.sqrt(scale)
    A, X, D = centroids*w, q*w, delta*w
    shrink = 0. if variance else .01
    z = D * np.sqrt(covariance / max(1.e-12, (D*D).mean()) / len(D))
    if D.shape[1] > D.shape[0]:
        V = A - (A @ z.T) @ np.linalg.solve(np.eye(len(z)) + z @ z.T, z)
        return _gram_fit(V @ A.T, X @ V.T, shrink)
    L = np.linalg.cholesky(np.eye(D.shape[1]) + z.T @ z)
    B = solve_triangular(L, A.T, lower=True).T
    Q = solve_triangular(L, X.T, lower=True).T
    return _gram_fit(B @ B.T, Q @ B.T, shrink)


def mixtures(reference, labels, query, recipe, seed, n=24576):
    """Make pseudo-spots by sampling whole cells; targets are sampled fractions."""
    rng = np.random.default_rng(seed)
    classes, code, counts = np.unique(labels, return_inverse=True, return_counts=True)
    c = len(classes)
    prior = proportions(counts)
    ratio = np.median(query.sum(1)) / np.median(reference.sum(1))
    cells = np.rint(np.clip(rng.lognormal(np.log(np.clip(ratio, 3., 24.)), .69, size=n), 1, 48)).astype(int)
    mass = proportions(prior**rng.uniform(0., 1.2, (n, 1)))
    concentration = np.exp(rng.uniform(np.log(.1), np.log(max(4., c)), (n, 1)))
    if recipe == 'dense':
        concentration *= 3.
    shape = mass * concentration + 1.e-4
    weights = rng.gamma(shape)
    # When all variates underflow, the small-concentration limit is one class.
    empty = np.flatnonzero(weights.sum(1) < 1.e-30)
    if len(empty):
        # Deterministic secondary stream to avoid perturbing nonempty draws.
        gen = np.random.default_rng(seed + 77)
        j = (gen.random(len(empty))[:, None] > mass[empty].cumsum(1)).sum(1)
        weights[empty, np.minimum(j, c-1)] = 1.
    prob = proportions(weights)
    i = np.repeat(np.arange(n), cells)
    cdf = np.cumsum(prob, 1)
    v = rng.random(len(i))
    classes = np.empty(len(i), dtype=int)
    for start in range(0, len(i), 16384):
        sl = slice(start, start + 16384)
        classes[sl] = (v[sl, None] > cdf[i[sl]]).sum(1).clip(0, c-1)
    j = counts.cumsum()[classes] - counts[classes] + rng.integers(0, counts[classes])
    cell = np.argsort(code, kind='stable')[j]
    M = sparse.csr_matrix((np.ones(len(i), np.float32), (i, cell)), shape=(n, len(reference)))
    simulated = M @ reference
    target = (M @ np.eye(c, dtype=np.float32)[code]) / cells[:, None]
    if recipe == 'noise':
        use = rng.random(n) < .4
        simulated[use] = rng.poisson(simulated[use])
    return simulated, target.astype(np.float32)


def mixture_prediction(reference, labels, query, recipe, seed=123, *, backend="auto"):
    """Predict cell fractions on three late checkpoints of a small MLP."""
    from .. import devices
    if not devices.active():
        return devices.execute(backend, "matched-reference",
                               lambda: mixture_prediction(reference, labels, query, recipe, seed))[0]
    with torch.random.fork_rng(devices=[]):
        torch.default_generator.manual_seed(seed)
        x, y = mixtures(reference, labels, query, recipe, seed)
        def features(a):
            return np.log1p(a) if recipe == 'counts' else np.sqrt(proportions(a))
        x, q = features(x), features(query)
        mean = x.mean(0, dtype=np.float64).astype('f4')
        sd = x.std(0, dtype=np.float64).astype('f4')
        sd = np.maximum(sd, max(sd.mean()*.3, 1.e-8))
        X = torch.from_numpy(np.clip((x - mean) / sd, -10, 10))
        Y = torch.from_numpy(y)
        Q = torch.from_numpy(np.clip((q - mean) / sd, -10, 10))
        model = nn.Sequential(nn.Linear(X.shape[1], 128), nn.SiLU(), nn.Dropout(.12),
                              nn.Linear(128, 64), nn.SiLU(), nn.Dropout(.08),
                              nn.Linear(64, Y.shape[1]))
        from ..devices import current
        if current() in ('directml', 'cuda'):
            from ..gpu_heads import small
            pred = small(model, X, Y, Q, 'matched', lambda: torch.randint(len(x), (256,)), 256)
            return proportions(np.mean(np.asarray(pred, dtype=float), axis=0))
        opt = torch.optim.AdamW(model.parameters(), lr=.0025)
        devices.note('annotation.matched', backend='cpu', steps=1000, batch=256,
                     checkpoints=[500,750,1000], inputs=int(X.shape[1]))
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=1000, eta_min=.0002)
        pred = []
        for step in range(1, 1001):
            idx = torch.randint(len(x), (256,))
            logp = model(X[idx]).log_softmax(1)
            truth = Y[idx]
            err = logp.exp() - truth
            loss = (-(logp*truth).sum(1) + .60*err.abs().sum(1) + 2*err.square().sum(1)).mean()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            sched.step()
            if step in (500, 750, 1000):
                with torch.no_grad():
                    model.eval()
                    pred.append(model(Q).softmax(1).numpy())
                    model.train()
        return proportions(np.mean(np.asarray(pred, dtype=float), axis=0))


def fit_components(reference, names, query, seed=123):
    r = np.asarray(reference, dtype=np.float32)
    x = np.asarray(query, dtype=np.float32)
    if r.shape[1] != x.shape[1] or (r.sum(1) <= 0).any() or (x.sum(1) <= 0).any():
        raise ValueError("Expected aligned reference and target with positive depths.")
    return {
        'profile_mean': profile_regression(r, names, x),
        'profile_var': profile_regression(r, names, x, variance=True),
        **{k: mixture_prediction(r, names, x, k, seed) for k in ('counts', 'dense', 'noise')},
    }


def combine(parts, prior, weight=.4, power=1.18, strength=.45):
    regression = (parts['profile_mean'] + parts['profile_var']) / 2.
    neural = (parts['counts'] + parts['dense'] + parts['noise']) / 3.
    p = proportions(((1-weight) * regression + weight * neural) ** power)
    return correct(p, proportions(prior), strength) if strength > 0 else p


def calibrated_mixture(parts, prior, reference, labels, query):
    """Choose the mildest sharpening within a paired one-SE reconstruction band.

    The target is the observed count profile, never cell-type truth. The SE is a
    stability tolerance and does not assume independent biological replicates.
    """
    classes = np.unique(labels)
    cell = proportions(np.asarray(reference, dtype=float))
    profile = np.stack([cell[labels == k].mean(0) for k in classes])
    obs = np.sqrt(proportions(np.asarray(query, dtype=float)))
    powers = (1., 1.1, 1.2, 1.3, 1.4, 1.5)
    candidates = [combine(parts, prior, power=e) for e in powers]
    errors = np.stack([np.square(np.sqrt(p @ profile) - obs).sum(1) for p in candidates])
    delta = errors - errors[errors.mean(1).argmin()]
    se = delta.std(1, ddof=1) / np.sqrt(len(obs)) if len(obs) > 1 else np.zeros(len(powers))
    take = np.flatnonzero(delta.mean(1) <= se + 1.e-12)[0]
    return candidates[take], powers[take]


def refine(pred, xy, sections, matched=True):
    """Never cross tissue sections. If there are no positions, leave fractions alone."""
    if xy is None:
        return pred, []
    sections = np.zeros(len(pred), int) if sections is None else np.asarray(sections)
    result = np.array(pred, dtype=np.float64, copy=True)
    diagnostics = []
    for key in np.unique(sections):
        ids = np.flatnonzero(sections == key)
        p = result[ids]
        graph, info = local_graph(np.asarray(xy)[ids], 1.7 if matched else 1.6)
        use = graph.diagonal() == 0.
        if matched:
            # Gate each type separately. A strong difference in local support
            # downweights exchange across the boundary, including exact zeros.
            w = weighted_graph(graph, p, .45)
            b = w @ p
            overlap = 2.*np.sqrt(p*b) / np.maximum(p+b, 1.e-15)
            result[ids] = .75*p + .25*proportions(p + overlap*(b-p))
            info["max_update"] = .25
        else:
            # Median lag association across types, measured before smoothing.
            # This is a conservative reliability heuristic, not a p-value.
            delta = p - p.mean(0)
            cross = np.sum((graph @ delta)[use]*delta[use], axis=0)
            scatter = np.sum(delta[use]**2, axis=0)
            lag = float(np.median(cross / np.maximum(scatter, 1.e-12)))
            gate = float(np.clip((lag*np.sqrt(use.sum()) - 3.) / 2., 0., 1.))
            w = weighted_graph(graph, p, .6)
            for _ in range(2):
                p = proportions(p + (.42*gate)*(w @ p-p))
            result[ids] = p
            info.update(median_lag=lag, reliability=gate, max_update=.42*gate)
        info["mean_neighbors"] = float(np.mean(np.diff(graph.indptr) - (~use).astype(int)))
        diagnostics.append(dict(section=str(key), points=len(ids), **info))
    return proportions(result), diagnostics

