"""Rebuild the synthetic cortical section included with the local SpaAnno UI.

No patient data, measured tissue, or benchmark data are used.
"""
from pathlib import Path
import argparse

import anndata as ad
import numpy as np
import pandas as pd
from scipy import sparse
from scipy.interpolate import CubicSpline

TYPES = ("L2/3 IT", "L4 IT", "L5 IT", "L6 CT", "Oligodendrocyte", "Astrocyte")
MARKERS = ("CUX2", "RORB", "BCL11B", "FOXP2", "PLP1", "GFAP")
SEED = 93054


def tissue():
    """Sample a synthetic, irregular section on an equilateral triangular lattice."""
    row, col = np.indices((54, 66))
    x = (col + 0.5 * (row % 2)).ravel()
    y = (row * np.sqrt(3) / 2).ravel()

    # Canvas coordinates start at the upper left. The outline is a closed
    # parametric spline. A horizontal ray test keeps only sites inside it.
    edge = np.array([
        (1, 29), (4, 25), (8, 23), (10, 20), (11, 16), (16, 12), (21, 10),
        (29, 5), (36, 3), (41, 3), (46, 4), (50, 3.5), (55, 2),
        (60, 2.5), (61, 6), (60, 9), (61, 14), (60, 16), (60, 20),
        (57, 22), (54, 25), (50, 28), (46, 28.5), (41, 31), (37, 33),
        (31, 34), (28, 33), (26, 34), (25, 37), (22, 39), (16, 41),
        (12, 40), (8, 39), (6, 37), (2, 35), (1, 29),
    ], dtype=float)
    knots = np.r_[0, np.cumsum(np.linalg.norm(np.diff(edge, axis=0), axis=1))]
    curve = CubicSpline(knots, edge, bc_type="periodic")(np.linspace(0, knots[-1], 361))
    keep = np.zeros(x.shape, dtype=bool)
    for (x0,y0), (x1,y1) in zip(curve[:-1], curve[1:]):
        if y1 != y0:
            keep ^= ((y0 > y) != (y1 > y)) & (x < x0 + (y-y0) * (x1-x0) / (y1-y0))
    for u, v, a, b in ((18, 31, 1.7, 0.95), (43, 23, 1.35, 0.85), (53, 10, 0.68, 0.8)):
        keep &= ((x-u)/a)**2 + ((y-v)/b)**2 > 1
    return np.c_[x[keep],y[keep]]


def proportions(x, y):
    """Smooth, overlapping layer-like zones and focal glial enrichment."""
    outer = CubicSpline([0, 6, 10, 14, 21, 29, 37, 44, 51, 56, 62],
                        [27, 23, 19, 13, 10, 5, 3, 3.7, 3.2, 2, 2.8])
    depth = (y - outer(x)) * (0.79 + 0.20 * np.tanh((x - 20) / 11))
    depth += 0.85*np.sin(x/4 + y/5) + 0.47*np.sin(x/2 - y/6)
    depth += 1.9*np.sin(x/7)*np.clip(depth/14, 0, 1)
    centers = np.array([2.0, 6.0, 10.2, 15.0, 21.5])
    spread = np.array([2.2, 1.95, 2.15, 2.6, 3.5])
    z = np.exp(-0.5 * ((depth[:,None]-centers)/spread)**2)
    z[:,0] += (depth<0)*0.5
    z[:,4] += 0.07 + 0.38*(depth>20)
    astro = 0.13 + 0.04*np.cos(x/3-y/2)
    for u, v, a, b in ((7,32,4,3.0), (22,27,2.6,2.3), (35,9,2.2,1.75),
                       (49,21,2.2,2.0), (55,14,2.0,2.1), (32,31,2.5,1.8)):
        astro += 1.75*np.exp(-0.5*(((x-u)/a)**2+((y-v)/b)**2))
    weights = np.column_stack((z,astro)) + 0.013
    return weights / weights.sum(axis=1, keepdims=True)


def make_example():
    rng = np.random.default_rng(SEED)
    genes = list(MARKERS) + [f"DEMO{i:03d}" for i in range(1, 210)] + ["MBP"]
    rates = np.tile(rng.uniform(0.08, 1.0, len(genes)), (len(TYPES), 1))
    rates[:, :6] = 0.025
    rates[np.arange(6),np.arange(6)] = [3.3, 3.1, 2.6, 2.7, 4.1, 2.9]
    rates[:, -1] = [0.04, 0.05, 0.03, 0.04, 4.0, 0.1]
    for k in range(6):
        rates[k, 6+26*k:6+26*(k+1)] += rng.uniform(1.6, 5.8, 26)

    cell_type = np.repeat(np.arange(len(TYPES)), 80)
    counts = rng.poisson(rates[cell_type]*rng.uniform(.78,1.22,(len(cell_type),1)))
    ids = pd.Index([f"REF_{i+1:04d}" for i in range(len(counts))], name="cell")
    ref = ad.AnnData(sparse.csr_matrix(counts, dtype=np.int32),
                     obs=pd.DataFrame({"cell_type":np.array(TYPES)[cell_type]}, index=ids),
                     var=pd.DataFrame(index=genes))
    ref.layers["counts"] = ref.X.copy()
    coords = tissue()
    mix = proportions(*coords.T)
    n = rng.integers(12, 23, size=len(mix))
    cells = np.vstack([rng.multinomial(k,p) for k,p in zip(n,mix)])
    # Sample from the latent profiles independently of the reference counts.
    mean = cells @ rates[:, :-1]
    mean *= rng.uniform(0.90,1.10,(len(mix),1))
    obs = rng.poisson(mean).astype(np.int32)
    ids = pd.Index([f"SPOT_{i+1:04d}" for i in range(len(n))], name="spot")
    query = ad.AnnData(sparse.csr_matrix(obs),
                       obs=pd.DataFrame({"section":"Cortex", "n_cells":n},index=ids),
                       var=pd.DataFrame(index=genes[:-1]))
    query.layers["counts"] = query.X.copy()
    query.obsm["spatial"] = coords
    ref.uns["synthetic"] = query.uns["synthetic"] = True
    return ref,query


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir", required=True, type=Path)
    folder = parser.parse_args().out_dir
    folder.mkdir(exist_ok=True, parents=True)
    files = [folder/"ref_in.h5ad",folder/"query_in.h5ad"]
    if any(p.exists() for p in files):
        parser.error("Please choose a new directory.")
    for p,adata in zip(files,make_example()):
        adata.write_h5ad(p, compression="gzip")
        print(p.name,adata.shape)


if __name__ == "__main__":
    main()

