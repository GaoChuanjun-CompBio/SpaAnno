"""Cross-specimen prediction. Only counts and grid coordinates enter at inference."""
import numpy as np
import torch
from scipy import sparse
from scipy.spatial import cKDTree
from torch import nn

from . import fusion

# The target has no influence on the training recipe or donor splits.
RECIPES = (
    ("log", "balanced", 62212),
    ("ratio", "tv", 2424),
    ("raw", "tv", 620),
    ("depth", "balanced", 225),
    ("aggregate", "tv", 62212),
)


def _unitize(a):
    a = np.maximum(a, 0.)
    return a / np.maximum(a.sum(axis=-1, keepdims=True), 1.e-30)


def _proximity(rows, counts, profile, coordinates, aggregate):
    near = np.zeros_like(profile[rows])
    local = np.zeros((len(rows), 2), dtype=np.float32)
    if len(rows) == 1:
        return profile[rows], local
    # Coordinates are integer grid indices. Keep all physical neighbours out
    # to 1.5 grid steps, including every diagonal of a square lattice.
    tree = cKDTree(coordinates[rows])
    edge = tree.sparse_distance_matrix(tree, 1.5 + 1.e-9, output_type="coo_matrix")
    use = edge.data > 0.
    d, i, j = edge.data[use], edge.row[use], edge.col[use]
    adj = sparse.coo_matrix((1./d, (i, j)), shape=edge.shape).tocsr()
    if aggregate:
        near[:] = np.sqrt(_unitize(adj @ counts[rows] + counts[rows]))
    else:
        mass = adj.sum(1).A1
        x = (adj @ profile[rows]) / np.maximum(mass[:, None], 1.e-8)
        x[mass == 0] = profile[rows[mass == 0]]
        near[:] = x
        degree = np.bincount(i, minlength=len(rows))
        local[:, 0] = degree / 8.
        local[:, 1] = np.bincount(i, weights=d, minlength=len(rows)) / degree.clip(1)
    return near, local


def features(counts, axis, mode):
    """Center expression, section-relative depth and optional local context."""
    x = np.asarray(counts, dtype=np.float32)
    depth = x.sum(axis=1, keepdims=True)
    if np.any(depth <= 0.) or not np.isfinite(x).all():
        raise ValueError("Expected positive, finite training and query library sizes.")
    p = x / depth
    log_depth = np.log1p(depth)
    relative = log_depth.copy()
    parts = [key.rsplit(":", 2) for key in axis]
    sections = np.asarray([s[0] for s in parts])
    coords = np.asarray([s[1:] for s in parts], dtype=float)
    neighbors = mode in ("both", "local", "aggregate")
    if neighbors:
        profile = np.sqrt(p)
        near = np.zeros_like(profile)
        local = np.zeros((len(x), 2), np.float32)
    for key in np.unique(sections):
        rows = np.flatnonzero(sections == key)
        relative[rows] -= np.median(log_depth[rows])
        if neighbors:
            near[rows], local[rows] = _proximity(rows, x, profile, coords, mode == "aggregate")
    if mode == "log":
        values = [np.log1p(p * 1.e4)]
    elif mode == "ratio":
        values = [p]
    elif mode == "raw":
        values = [np.log1p(x)]
    elif mode == "depth":
        return np.hstack([np.sqrt(p), relative, log_depth])
    elif neighbors:
        values = [profile]
        if mode != "aggregate":
            values.append(local)
        if mode != "local":
            values.append(near)
    else:
        raise ValueError(f"Unknown feature set {mode!r}")
    return np.hstack(values + [relative]).astype(np.float32, copy=False)


def _train(x, y, q, objective, seed):
    rng = np.random.default_rng(seed)
    torch.default_generator.manual_seed(seed)
    stack = np.vstack(x)
    mean = stack.mean(0, dtype=float).astype("f4")
    sd = stack.std(0, dtype=float).astype("f4")
    sd = np.maximum(sd, np.median(sd[:-1]) * .5 + 1.e-6)
    del stack

    def normalize(data):
        return torch.from_numpy(np.clip((data-mean)/sd, -8., 8.).astype("f4"))

    data = [normalize(v) for v in x]
    labels = [torch.from_numpy(np.asarray(v, dtype=np.float32)) for v in y]
    target = normalize(q)
    net = nn.Sequential(nn.Linear(q.shape[1], 128), nn.SiLU(), nn.Dropout(.1),
                        nn.Linear(128, 64), nn.SiLU(), nn.Dropout(.1),
                        nn.Linear(64, y[0].shape[1]))
    from ..devices import current
    if current() in ('directml', 'cuda'):
        from ..gpu_heads import small
        sizes = [len(a) for a in data]
        starts = np.cumsum([0]+sizes[:-1])
        def sample():
            return np.concatenate([rng.integers(n, size=64)+s for n, s in zip(sizes, starts)])
        snapshots = small(net, torch.cat(data), torch.cat(labels), target, objective,
                          sample, 64*len(data))
        return _unitize(np.asarray(snapshots, dtype=float)).mean(axis=0)
    opt = torch.optim.AdamW(net.parameters(), lr=.0015, weight_decay=.001)
    from ..devices import note
    note('annotation.'+objective, backend='cpu', steps=600, batch=len(data)*64,
         checkpoints=[400,500,600], inputs=int(q.shape[1]))
    snapshots = []
    for step in range(1, 601):
        selected = [rng.integers(len(m), size=64) for m in data]
        inputs = torch.cat([a[i] for a, i in zip(data, selected, strict=True)])
        truth = torch.cat([b[i] for b, i in zip(labels, selected, strict=True)])
        log_prob = net(inputs).log_softmax(1)
        residual = log_prob.exp() - truth
        tv = (residual.square() + .0005**2).sqrt().sum(1).mean() / 2
        ce = -(log_prob * truth).sum(1).mean()
        if objective == "balanced":
            loss = tv + .35 * ce + .8 * residual.square().sum(1).mean()
        else:
            loss = tv + .12 * ce
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        if step in (400, 500, 600):
            with torch.no_grad():
                net.eval()
                snapshots.append(net(target).softmax(1).numpy().astype(float))
                net.train()
    return _unitize(np.stack(snapshots)).mean(axis=0)


def learn(blocks, query, query_axis, recipe, *, backend="auto"):
    from .. import devices
    if not devices.active():
        return devices.execute(backend, "donor-head",
                               lambda: learn(blocks, query, query_axis, recipe))[0]
    mode, objective, seed = recipe
    x, y = [], []
    for frames in blocks.values():
        x.append(np.vstack([features(grid, axis, mode) for grid, axis, _, _ in frames]))
        y.append(np.vstack([truth for _, _, truth, _ in frames]))
    q = features(query, query_axis, mode)
    with torch.random.fork_rng(devices=[]):
        return _train(x, y, q, objective, seed)


def components(blocks, query, query_axis, classes, progress=None, *, backend="auto"):
    """Fit the same five views for all studies, with equal donor weights."""
    from .. import devices
    if not devices.active():
        return devices.execute(backend, "donor-transfer",
                               lambda: components(blocks, query, query_axis, classes, progress))[0]
    predictions = []
    for recipe in RECIPES:
        pred = learn(blocks, query, query_axis, recipe)
        predictions.append(pred)
        if progress is not None:
            progress(recipe, pred)
    return fusion.parts(blocks, query, np.stack(predictions))
