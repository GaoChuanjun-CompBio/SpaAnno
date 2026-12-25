"""Deterministic L1-optimal common-class adjustment for finite grid counts."""
from collections import Counter
import numpy as np
from scipy.special import bdtr


def integer_assignment(p, n):
    """Return integer minimizers of sum E |K_j - Binomial(n, p_j)|.

    For each class the marginal cost of adding its (k+1)st cell is twice
    the binomial CDF at k minus one. Start at floor(n p), distribute the
    shortfall and exchange the worst allocated and best unallocated cells
    until ordered. For equal costs, earlier columns take precedence.
    """
    p = np.asarray(p, dtype=float)
    n = np.broadcast_to(np.asarray(n, dtype=np.int64), (len(p),))[:, None]
    if not np.isfinite(p).all() or (p < 0.).any() or (p > 1.).any() or np.any(n < 1):
        raise ValueError("Expected positive grid sizes and probabilities in [0,1].")
    if not np.allclose(p.sum(1), 1., rtol=0., atol=1.e-9):
        raise ValueError("Expected conditional probabilities to sum to one.")
    counts = np.floor(p*n).astype(np.int64)

    def next_cost(k, number, probability):
        return np.where((probability > 0.) & (k < number),
                        bdtr(np.minimum(k, number-1), number, probability), np.inf)

    left = n - counts.sum(1, keepdims=True)
    if np.any(left < 0):
        raise ArithmeticError("Invalid initial allocation.")
    nxt = next_cost(counts, n, p)
    order = np.argsort(nxt, axis=1, kind='stable')
    ix, j = np.where(np.arange(p.shape[1])[None, :] < left)
    counts[ix, order[ix, j]] += 1
    rows = np.arange(len(p))
    while len(rows):
        k, number, pr = counts[rows], n[rows], p[rows]
        add = next_cost(k, number, pr)
        remove = np.where(k > 0, bdtr(np.maximum(k-1, 0), number, pr), -np.inf)
        src = k.shape[1] - 1 - remove[:, ::-1].argmax(axis=1)
        dest = add.argmin(axis=1)
        r = np.arange(len(k))
        a, b = remove[r, src], add[r, dest]
        swap = (a > b) | ((a == b) & (src > dest))
        if not np.any(swap):
            break
        rows = rows[swap]
        counts[rows, src[swap]] -= 1
        counts[rows, dest[swap]] += 1
    if np.any(counts.sum(1) != n[:, 0]) or np.any(counts[p == 0.]) or (counts < 0).any():
        raise ArithmeticError("Inconsistent cell allocation.")
    return counts


def adjust(base, common, sizes, strength=.5):
    """Each donor contributes its three training-grid quartiles equally."""
    if not 0. <= strength <= 1.:
        raise ValueError("Invalid grid adjustment strength.")
    columns = sorted(common)
    eligible = [v for v in sizes.values() if v]
    info = {"common_types": columns, "source_grid_size_quartiles": sizes}
    if len(columns) < 2 or len(eligible) < 2:
        return base.copy(), dict(info, changed_grids=0, mode="insufficient_support")
    raw = base[columns].to_numpy(copy=True)
    mass = raw.sum(axis=1)
    p = np.clip(np.divide(raw, mass[:, None], out=np.zeros_like(raw), where=mass[:, None] > 0),0.,1.)
    weights = Counter(n for observed in eligible for n in observed)
    total = sum(weights.values())
    proposal = np.zeros_like(raw)
    for size, weight in sorted(weights.items()):
        cells = np.floor(size * mass + .5).astype(np.int64)
        keep = cells > 0
        action = raw.copy()
        if np.any(keep):
            k = integer_assignment(p[keep], cells[keep])
            action[keep] = (k / cells[keep,None]) * mass[keep,None]
        proposal += (weight / total) * action
    result = base.copy()
    result[columns] = (1.-strength)*raw + strength*proposal
    changed = np.max(np.abs(result.to_numpy()-base.to_numpy()), axis=1)>1.e-12
    return result, dict(info, changed_grids=int(changed.sum()), mode="finite_grid")
