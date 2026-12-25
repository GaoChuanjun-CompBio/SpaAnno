"""Generate small, independent reference and unlabelled spatial RNA count data."""

import argparse
from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd
from scipy import sparse


def make_data():
    rng = np.random.default_rng(71)
    types = np.array(["Type_A", "Type_B", "Type_C"])
    genes = [f"GENE{i:03d}" for i in range(1, 145)] + ["REF_ONLY"]
    base = rng.uniform(0.25, 2.5, len(genes))
    rates = np.tile(base, (len(types), 1))
    for index in range(len(types)):
        rates[index, 32 * index : 32 * (index + 1)] += rng.uniform(6, 14, 32)
    rates[:, -1] = [6, 0.5, 0.25]

    reference_types = np.repeat(np.arange(len(types)), 72)
    reference_counts = rng.poisson(
        rates[reference_types] * rng.uniform(0.8, 1.2, (len(reference_types), 1))
    ).astype(np.int32)
    cells = pd.Index([f"cell_{i:03d}" for i in range(len(reference_types))], name="cell")
    reference = ad.AnnData(
        sparse.csr_matrix(reference_counts),
        obs=pd.DataFrame({"cell_type": types[reference_types]}, index=cells),
        var=pd.DataFrame(index=genes),
    )
    reference.layers["counts"] = reference.X.copy()

    coords = np.array([(x, y) for y in range(6) for x in range(9)], dtype=int)
    spots = pd.Index([f"spot_{x}_{y}" for x, y in coords], name="spot")
    cell_counts = np.empty((len(spots), len(types)), dtype=int)
    for i, (x, y) in enumerate(coords):
        main_type = x // 3
        cell_counts[i, main_type] = 8 + y % 3
        cell_counts[i, (main_type + 1) % 3] = 3 - y % 3
        cell_counts[i, (main_type + 2) % 3] = 1
    # Generate fresh counts independently of the reference cells. The query omits
    # REF_ONLY and deliberately stores shared genes in the opposite order.
    spatial_counts = rng.poisson(cell_counts @ rates[:, :-1]).astype(np.int32)
    spatial = ad.AnnData(
        sparse.csr_matrix(spatial_counts[:, ::-1]),
        obs=pd.DataFrame({"n_cells": cell_counts.sum(1)}, index=spots),
        var=pd.DataFrame(index=genes[:-1][::-1]),
    )
    spatial.layers["counts"] = spatial.X.copy()
    spatial.obsm["spatial"] = coords.astype(float)
    fractions = pd.DataFrame(cell_counts / cell_counts.sum(1)[:, None], index=spots, columns=types)
    return reference, spatial, fractions


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir", type=Path, required=True)
    directory = parser.parse_args().out_dir
    directory.mkdir(parents=True, exist_ok=True)
    names = ("reference.h5ad", "spatial.h5ad", "known_fractions.csv")
    if any((directory / name).exists() for name in names):
        parser.error("Choose an output directory without existing demo files.")
    reference, spatial, fractions = make_data()
    reference.write_h5ad(directory / names[0])
    spatial.write_h5ad(directory / names[1])
    fractions.to_csv(directory / names[2])
    print(f"Wrote {reference.n_obs} labelled reference cells and {spatial.n_obs} unlabelled spots.")
    print("known_fractions.csv contains synthetic ground truth for evaluation only.")


if __name__ == "__main__":
    main()
