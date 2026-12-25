"""Expression enhancement on spatial spots, fitted independently per section."""

import anndata as ad
import numpy as np
import pandas as pd
from scipy import sparse
import hashlib
import json
import warnings
from threadpoolctl import threadpool_limits

from .dual import fit
from .adaptive import Recovery


def _expression(data, layer, name, integer):
    key = layer if layer is not None else ("counts" if "counts" in data.layers else "X")
    if key != "X" and key not in data.layers:
        raise ValueError(f"Missing {name} expression layer {key!r}.")
    matrix = data.X if key == "X" else data.layers[key]
    if matrix is None or not data.n_obs or not data.n_vars:
        raise ValueError(f"Empty {name} expression matrix.")
    if not data.obs_names.is_unique or not data.var_names.is_unique:
        raise ValueError(f"{name} observation and gene identifiers must be unique.")
    values = matrix.data if sparse.issparse(matrix) else np.asarray(matrix)
    if not np.isfinite(values).all() or (values < 0).any():
        raise ValueError(f"{name} expression must be finite and nonnegative.")
    if integer and not np.equal(values, np.floor(values)).all():
        raise ValueError(f"{name} must contain untransformed counts.")
    return matrix.tocsr() if sparse.issparse(matrix) else np.asarray(matrix)


def _col(data, key):
    if key not in data.obs or data.obs[key].isna().any():
        raise ValueError(f"Expected a complete obs column {key!r}.")
    values = data.obs[key].astype(str).to_numpy()
    if np.any(np.char.strip(values.astype(str)) == ""):
        raise ValueError(f"Empty labels in obs[{key!r}].")
    return values


def _dense(x, dtype):
    if sparse.issparse(x):
        x = x.toarray()
    return np.asarray(x, dtype=dtype)


def _genes(values, names, label):
    if isinstance(values, str):
        values = [values]
    requested = pd.Index(values)
    if (not len(requested) or not requested.is_unique or
            not requested.isin(names).all()):
        raise ValueError(f"{label} must be a nonempty set of unique, available gene identifiers.")
    return requested


def _select_panel(raw, variables, shared, n_hvgs, exclude):
    import scanpy as sc
    pool = variables[variables.isin(shared) & ~variables.isin(exclude)]
    if not len(pool):
        raise ValueError("No fitting genes left. Supply shared genes distinct from masked targets.")
    if len(pool) <= n_hvgs:
        return pool
    log = np.log1p(_dense(raw[:, variables.get_indexer(pool)], "f4"))
    if not np.any(log.var(axis=0) > 0):
        raise ValueError("No reference variation on the available panel.")
    frame = ad.AnnData(log, var=pd.DataFrame(index=pool.copy()))
    keep = sc.pp.highly_variable_genes(frame, flavor="seurat", n_top_genes=n_hvgs, inplace=False)
    chosen = pool[keep["highly_variable"].to_numpy()]
    if not len(chosen):
        raise ValueError("No reference HVGs. Supply a nonempty shared fit panel explicitly.")
    return chosen


def _default_folds(names):
    # Disjoint folds stable under row permutations, independent of expression.
    idx = sorted(range(len(names)), key=lambda i: hashlib.sha256(
        ("spaanno-ad-real-spot-v1|" + str(names[i])).encode("utf-8")).digest())
    folds = np.empty(len(names), int)
    folds[idx] = np.arange(len(names)) % 5
    return folds.astype(str)


def enhance(reference, query, *, cells_per_spot_key=None, per_cell=False, projection_only=False,
            cell_type_key="cell_type", spatial_key="spatial", section_key=None, fold_key=None,
            reference_layer=None, query_layer=None, genes=None, fit_genes=None, epochs=None,
            n_hvgs=256, max_cells_per_type=12, backend="auto"):
    """Return predicted molecules per cell and mapping metadata. Inputs are read only.

    A supplied target list is excluded from the fit panel. With a fold column,
    predictions use target observations only outside the predicted fold, within
    the same section. Without explicit folds, deterministic five-fold prediction
    is used. In the unrestricted all-gene output check var['used_for_mapping']:
    genes used as inputs are enhancements, not held-gene predictions.
    """
    from .. import devices
    if not devices.active():
        def invoke():
            return enhance(reference, query, cells_per_spot_key=cells_per_spot_key,
                           per_cell=per_cell, projection_only=projection_only,
                           cell_type_key=cell_type_key, spatial_key=spatial_key,
                           section_key=section_key, fold_key=fold_key,
                           reference_layer=reference_layer, query_layer=query_layer,
                           genes=genes, fit_genes=fit_genes, epochs=epochs, n_hvgs=n_hvgs,
                           max_cells_per_type=max_cells_per_type, backend=devices.current())
        result, report = devices.execute(backend, "enhance", invoke)
        result.uns["execution_json"] = json.dumps(report, allow_nan=False)
        return result
    if backend == "auto":
        backend = devices.current()
    if sum((cells_per_spot_key is not None, bool(per_cell), bool(projection_only))) != 1:
        raise ValueError("Specify measured cell occupancy, per-cell input, or projection only.")
    if n_hvgs < 1 or max_cells_per_type < 1:
        raise ValueError("HVG and reference cell limits must be positive.")
    if epochs is not None:
        warnings.warn("The deterministic mapping no longer uses epochs. Remove --epochs.",
                      FutureWarning, stacklevel=2)
    if fold_key is not None and projection_only:
        raise ValueError("A mask fold requires local residual correction.")
    ref = _expression(reference, reference_layer, "reference", integer=True)
    target = _expression(query, query_layer, "query", integer=not per_cell)
    if spatial_key not in query.obsm:
        raise ValueError(f"Missing query.obsm[{spatial_key!r}].")
    xy = np.asarray(query.obsm[spatial_key], dtype=float)
    if xy.shape != (query.n_obs, 2) or not np.isfinite(xy).all():
        raise ValueError("Expected finite physical x,y coordinates for each spot.")
    sections = np.zeros(query.n_obs, dtype=int) if section_key is None else _col(query, section_key)
    folds = None if fold_key is None else _col(query, fold_key)
    occupancy = np.ones(query.n_obs, dtype=float)
    if cells_per_spot_key is not None:
        if cells_per_spot_key not in query.obs:
            raise ValueError(f"Missing cell occupancy column {cells_per_spot_key!r}.")
        occupancy = query.obs[cells_per_spot_key].to_numpy(dtype=float)
        if (not np.isfinite(occupancy).all() or (occupancy < 1).any()
                or not np.equal(occupancy, np.floor(occupancy)).all()):
            raise ValueError("Spot occupancy must contain positive integer cell counts.")
    labels = _col(reference, cell_type_key)
    rng = np.random.default_rng(42)
    selected = []
    for label in np.unique(labels):
        pool = np.flatnonzero(labels == label)
        selected.extend(pool if len(pool) <= max_cells_per_type
                        else rng.choice(pool, max_cells_per_type, replace=False))
    selected = np.sort(selected)
    raw = ref[selected]
    reference_genes = reference.var_names
    out = _genes(genes, reference_genes, "Output genes") if genes is not None else None
    if fit_genes is None:
        fits = _select_panel(raw, reference_genes, query.var_names, n_hvgs,
                             [] if out is None else out)
    else:
        shared = reference_genes.intersection(query.var_names)
        fits = _genes(fit_genes, shared, "Fit genes")
        if out is not None and out.isin(fits).any():
            raise ValueError("Explicit fit and output genes must be disjoint.")
    if out is None:
        out = reference_genes[~reference_genes.isin(fits)] if folds is not None else reference_genes
    if not len(out):
        raise ValueError("No non-fit genes left. Request fewer HVGs or supply separate panels.")
    R = _dense(raw[:, reference_genes.get_indexer(fits)], float)
    ref_out = _dense(raw[:, reference_genes.get_indexer(out)], float)
    measured = out.isin(query.var_names)
    local = np.flatnonzero(measured) if not projection_only else np.empty(0, int)
    mapping = np.empty((query.n_obs, len(selected)), float)
    corrected = np.empty((query.n_obs, len(out)), float)
    baseline = np.empty_like(corrected)
    scale, alpha = np.empty(query.n_obs), np.empty(query.n_obs)
    context_weight, exposure = np.empty(query.n_obs), np.empty(query.n_obs)
    exposure_weight, lag_weight = np.empty(query.n_obs), np.empty(query.n_obs)
    coherence = np.empty(query.n_obs)
    used = np.zeros(query.n_obs, dtype=int)
    mix_count = np.zeros_like(used)
    mix_sum = np.zeros(len(used), float)
    regional_sum = np.zeros(len(used), float)
    detail_sum = np.zeros(len(used), float)
    assigned = np.empty(query.n_obs, dtype=object)
    audit = []
    query_fit = target[:, query.var_names.get_indexer(fits)]
    with threadpool_limits(1):
        for section in np.unique(sections):
            ix = np.flatnonzero(sections == section)
            x = _dense(query_fit[ix], float)
            model = fit(x, R, xy[ix], backend=backend)
            devices.note("expression.mapping", backend=backend, passes=list(model.solver_path))
            mapping[ix], scale[ix] = model.normalized()
            alpha[ix] = model.alpha
            coherence[ix] = model.coherence
            exposure_weight[ix] = 0.
            context_weight[ix] = model.context_weight() * model.mismatch
            lag_weight[ix] = .75 * (1. - model.mismatch)
            exposure[ix] = model.exposure()
            baseline[ix] = model.scores() @ ref_out
            corrected[ix] = baseline[ix]
            plan_folds = _default_folds(query.obs_names[ix]) if folds is None else folds[ix]
            assigned[ix] = plan_folds
            meta = dict(mapping_solver=list(model.solver_path), section=str(section), points=len(ix), geometry=model.geometry,
                        pooled_gap=model.gap, intensity=model.intensity, recovery=[],
                        center_retention=model.retention, amplitude=model.amplitude,
                        detection_factor=model.density)
            audit.append(meta)
            if not len(local):
                continue
            size = max(1, min(1024, 2_000_000 // len(ix)))
            plan = Recovery(x, xy[ix], model, backend=backend,
                            expected_folds=len(np.unique(plan_folds)), repeat_masks=len(local)>size)
            devices.note("expression.recovery", backend=("cpu" if backend=="fast-cpu" else backend),
                         counts=plan.stats)
            meta["regional"] = plan.conditions.region.diagnostics()
            arms = {key: model.scores(key) for key in ("learned", "self")}
            # Bound transient memory. Pool the calibration within each reported batch.
            meta["gene_batch_size"] = size
            for start in range(0, len(local), size):
                pos = local[start:start+size]
                panel = query.var_names.get_indexer(out[pos])
                projections = {key: a @ ref_out[:, pos] for key, a in arms.items()}
                for fold in np.unique(plan_folds):
                    tr = np.flatnonzero(plan_folds != fold)
                    te = np.flatnonzero(plan_folds == fold)
                    obs = _dense(target[ix[tr]][:, panel], float) / occupancy[ix[tr], None]
                    fit_out = plan.predict(tr, te, obs, projections)
                    corrected[np.ix_(ix[te], pos)] = fit_out.prediction
                    used[ix[te]] = fit_out.degree
                    mix = fit_out.comparison.get('dual_fraction_by_spot')
                    if mix is not None:
                        mix_sum[ix[te]] += mix * len(pos)
                        mix_count[ix[te]] += len(pos)
                        detail_sum[ix[te]] += fit_out.comparison.get("detail_weight_by_spot", 0.) * len(pos)
                        regional_sum[ix[te]] += fit_out.comparison.get("regional_fraction", 0.) * len(pos)
                    meta["recovery"].append(dict(fold=str(fold), visible=len(tr),
                                                 predicted=len(te), start=start, **fit_out.summary))
    if (not np.isfinite(corrected).all() or np.min(corrected) < 0 or
            not np.allclose(mapping.sum(1), 1., rtol=0., atol=1.e-9)):
        raise ArithmeticError("Invalid spatial predictions or mapping weights.")
    result = ad.AnnData(corrected, obs=pd.DataFrame(index=query.obs_names.copy()),
                        var=pd.DataFrame(index=out.copy()))
    for key in (section_key, fold_key, cells_per_spot_key):
        if key is not None:
            result.obs[key] = query.obs[key].copy()
    result.var["source"] = np.where(measured & bool(len(local)) & bool(used.any()),
                                     "reference_and_neighbors", "reference_projection")
    result.var["used_for_mapping"] = out.isin(fits)
    result.obs["n_residual_neighbors"] = used
    result.obs["dual_fraction"] = np.divide(
        mix_sum, mix_count, out=np.full(len(used), np.nan), where=mix_count>0
    )
    result.obs["detail_weight"] = np.divide(
        detail_sum, mix_count, out=np.zeros(len(used), float), where=mix_count>0
    )
    result.obs["regional_fraction"] = np.divide(
        regional_sum, mix_count, out=np.zeros(len(used), float), where=mix_count>0
    )
    result.obs["reference_scale"] = scale
    result.obs["spatial_graph_weight"] = alpha
    result.obs["spatial_coherence_factor"] = coherence
    result.obs["context_spatial_weight"] = context_weight
    result.obs["relative_exposure"] = exposure
    result.obs["exposure_spatial_weight"] = exposure_weight
    result.obs["lag_spatial_weight"] = lag_weight
    if len(local):
        result.obs["reconstruction_fold"] = assigned.astype(str)
    result.obsm["spatial"] = xy.copy()
    result.obsm["spot_to_reference"] = mapping
    result.layers["reference_baseline"] = baseline
    result.uns["reference_cell_ids"] = reference.obs_names[selected].to_numpy(dtype=str)
    result.uns["fit_genes"] = fits.to_numpy(dtype=str)
    result.uns["mapping_backend"] = str(backend)
    result.uns["units"] = "estimated molecules per cell"
    result.uns["sections_json"] = json.dumps(audit, allow_nan=False)
    return result
