"""Check outputs on the companion synthetic example without supplying truth to SpaAnno."""

import argparse
from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd
from scipy import sparse


def dense(matrix):
    return matrix.toarray() if sparse.issparse(matrix) else np.asarray(matrix)


def check_fractions(truth_path, prediction_path, spatial):
    truth = pd.read_csv(truth_path, index_col=0)
    pred = pd.read_csv(prediction_path, index_col=0)
    if not pred.index.equals(spatial.obs_names) or not pred.index.equals(truth.index):
        raise ValueError("Predicted spot IDs or their order differ from the query.")
    if set(pred.columns) != set(truth.columns) or not pred.columns.is_unique:
        raise ValueError("Predicted types differ from the simulated reference types.")
    pred = pred.loc[:, truth.columns]
    values = pred.to_numpy()
    if not np.isfinite(values).all() or (values < 0).any():
        raise ValueError("Fractions must be finite and nonnegative.")
    if not np.allclose(values.sum(1), 1, atol=1e-6, rtol=0):
        raise ValueError("Fractions do not add to one at every spot.")
    correct = (pred.idxmax(axis=1) == truth.idxmax(axis=1)).mean()
    tv = 0.5 * np.abs(values - truth.to_numpy()).sum(1).mean()
    print(f"Annotation: {len(pred)} spots, {len(pred.columns)} types, "
          f"dominant-type agreement {correct:.1%}, mean total variation {tv:.4f}.")
    # Only for this simulated fixture, whose three types have distinct marker genes.
    if correct < 0.90:
        raise ValueError("Dominant types do not match at least 90% of the synthetic spots.")


def check_enhancement(path, spatial):
    result = ad.read_h5ad(path)
    if not result.obs_names.equals(spatial.obs_names) or not result.var_names.is_unique:
        raise ValueError("Enhanced matrix must preserve spot IDs and have unique gene IDs.")
    enhanced = dense(result.X)
    baseline = dense(result.layers["reference_baseline"])
    weights = dense(result.obsm["spot_to_reference"])
    for name, matrix in (("enhanced", enhanced), ("baseline", baseline), ("mapping", weights)):
        if not np.isfinite(matrix).all() or (matrix < 0).any():
            raise ValueError(f"Nonfinite or negative entries in the {name} matrix.")
    if not np.allclose(weights.sum(1), 1, atol=1e-5, rtol=0):
        raise ValueError("Spot-to-reference mapping weights do not add to one.")
    measured = result.var_names.isin(spatial.var_names)
    if measured.any() and np.allclose(enhanced[:, measured], baseline[:, measured], atol=1e-6, rtol=0):
        raise ValueError("All measured demo genes have unchanged reference projections.")
    if (~measured).any() and not np.allclose(enhanced[:, ~measured], baseline[:, ~measured], atol=1e-6, rtol=0):
        raise ValueError("Genes absent from the spatial panel must use the reference projection.")
    print(f"Enhancement: {result.n_obs} spots, {result.n_vars} genes, "
          f"{int((~measured).sum())} reference-only genes.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--fractions", type=Path, help="Spot-by-type CSV produced by annotate.")
    parser.add_argument("--enhanced", type=Path, help="AnnData file produced by enhance.")
    args = parser.parse_args()
    if not args.fractions and not args.enhanced:
        parser.error("Provide at least one of --fractions and --enhanced.")
    spatial = ad.read_h5ad(args.data_dir / "spatial.h5ad")
    if args.fractions:
        check_fractions(args.data_dir / "known_fractions.csv", args.fractions, spatial)
    if args.enhanced:
        check_enhancement(args.enhanced, spatial)


if __name__ == "__main__":
    main()
