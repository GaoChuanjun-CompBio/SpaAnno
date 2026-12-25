"""Adjust predictions of common types for the cell counts in training grids."""
from collections import Counter
import numpy as np
from scipy.special import bdtr


def donor_sizes(histogram):
    counts = sorted((int(size), int(freq)) for size, freq in histogram.items())
    if not counts:
        return []
    assert all(n > 0 and f > 0 for n, f in counts)
    sizes = np.array([n for n, _ in counts])
    cumulative = np.cumsum([f for _, f in counts])
    # The inverse empirical CDF returns measured integer sizes even for few grids.
    thresholds = (cumulative[-1] * np.arange(1, 4) + 3) // 4
    return sizes[np.searchsorted(cumulative, thresholds)].tolist()


def optimal_counts(probs, cells):
    """Integer minimizer of expected L1 on the simplex for each row."""
    rows, types = probs.shape
    result = np.zeros((rows, types), dtype=int)
    if rows == 0:
        return result
    assert cells > 0
    increments = np.arange(cells, dtype=int)
    batch = max(1, min(128, 250000 // (cells * types)))
    for start in range(0, rows, batch):
        p = probs[start:start + batch]
        cost = bdtr(increments, cells, p[:, :, None])
        cost[p == 0.] = np.inf
        assert not np.isnan(cost).any()
        chosen = np.argsort(cost.reshape(len(p), -1), axis=1, kind="stable")[:, :cells]
        labels = chosen // cells
        for i, row in enumerate(labels):
            result[start+i] = np.bincount(row, minlength=types)
    np.testing.assert_array_equal(result.sum(axis=1), cells)
    assert not np.any(result[probs == 0.])
    return result


def estimate(base, common, source_histograms):
    columns = sorted(common)
    sizes = {d: donor_sizes(h) for d, h in source_histograms.items()}
    eligible = [v for v in sizes.values() if v]
    info = {"common_types": columns, "source_grid_size_quartiles": sizes}
    if len(columns) < 2 or len(eligible) < 2:
        return base.copy(), dict(info, changed_grids=0, mode="insufficient_support")
    raw = base[columns].to_numpy(copy=True)
    assert np.isfinite(raw).all() and raw.min() >= 0
    mass = raw.sum(axis=1)
    p = np.divide(raw, mass[:, None], out=np.zeros_like(raw), where=mass[:, None] > 0)
    p = np.clip(p, 0., 1.)
    size_weights = Counter(n for observed in eligible for n in observed)
    total_weight = sum(size_weights.values())
    proposed = np.zeros_like(raw)
    for size, weight in sorted(size_weights.items()):
        effective = np.floor(size * mass + .5).astype(int)
        for cells in np.unique(effective):
            mask = effective == cells
            if cells == 0:
                action = raw[mask]
            else:
                k = optimal_counts(p[mask], int(cells))
                action = (k / cells) * mass[mask, None]
            proposed[mask] += (weight / total_weight) * action
    result = base.copy()
    result[columns] = .5 * (proposed + raw)
    np.testing.assert_allclose(base.sum(axis=1), result.sum(axis=1), atol=1e-12, rtol=0)
    assert np.array_equal(result.to_numpy()[base.to_numpy() == 0], base.to_numpy()[base.to_numpy() == 0])
    np.testing.assert_array_equal(result.drop(columns=columns), base.drop(columns=columns))
    changed = np.abs(result.to_numpy() - base.to_numpy()).max(axis=1) > 1e-12
    return result, dict(info, changed_grids=int(changed.sum()), mode="finite_grid")
