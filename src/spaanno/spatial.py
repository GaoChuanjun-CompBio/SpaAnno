"""Physical-coordinate smoothing for the SpaAnno v2 type-head proportions.

Supply one section at a time. Coordinate rows must follow the order of the
prediction table, have distinct positions, and contain finite numbers. For
an active smoother, use 1 <= k < number of spots and 0 < alpha <= 1.
The original implementation uses scikit-learn's Euclidean nearest neighbors;
the choice among equidistant neighbors may depend on the library version.
"""

import numpy as np
import pandas as pd
from sklearn.neighbors import NearestNeighbors


EPS = 1e-8


def normalize_rows(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=np.float64)
    x[~np.isfinite(x)] = 0.0
    x[x < 0] = 0.0
    return x / np.maximum(x.sum(axis=1, keepdims=True), EPS)

def spatial_post_smooth(
    pred_df: pd.DataFrame,
    coords: np.ndarray,
    k: int,
    alpha: float,
    n_iter: int,
) -> pd.DataFrame:
    """
    Physical-coordinate kNN smoothing.

    P_new = (1 - alpha) * P_self + alpha * mean(P_neighbors)
    """
    if alpha <= 0 or n_iter <= 0:
        return pred_df.copy()

    coords = np.asarray(coords, dtype=np.float64)
    p = normalize_rows(pred_df.values.copy())

    nn = NearestNeighbors(n_neighbors=k + 1, metric="euclidean")
    nn.fit(coords)
    _, idx = nn.kneighbors(coords)
    idx = idx[:, 1:]  # remove self

    smoothed = p.copy()
    for _ in range(n_iter):
        neighbor_mean = smoothed[idx].mean(axis=1)
        smoothed = (1.0 - alpha) * smoothed + alpha * neighbor_mean
        smoothed = normalize_rows(smoothed)

    return pd.DataFrame(smoothed, index=pred_df.index, columns=pred_df.columns)
