#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
SpaAnno-v2 matched pseudo-spot generator.

目的
----
修复原 pseudo training distribution 偏 sharp 的问题。

核心改动：
1. sparse_fraction 默认 0.3，而不是 0.5
2. smooth Dirichlet alpha 默认 2.5，而不是 1.0
3. sparse active types 最少为 2，避免 one-hot pseudo 过多
4. smooth pseudo expression 加 Poisson resampling noise
5. 输出前统一 normalize_total + log1p，和 ST 输入保持一致

返回对象字段与旧 pseudo_spot_v2 兼容：
    X
    proportions
    obs
    var_names
    cell_type_names
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional, Dict, Any
import numpy as np
import pandas as pd
import scipy.sparse as sp
import anndata as ad


EPS = 1e-8


@dataclass
class MatchedPseudoSpotData:
    X: np.ndarray
    proportions: np.ndarray
    obs: pd.DataFrame
    var_names: List[str]
    cell_type_names: List[str]
    params: Dict[str, Any]


def _to_dense(x) -> np.ndarray:
    if sp.issparse(x):
        return x.toarray()
    return np.asarray(x)


def _normalize_total_log1p_counts(x_counts: np.ndarray, target_sum: float = 1e4) -> np.ndarray:
    x_counts = x_counts.astype(np.float32, copy=False)
    lib = x_counts.sum(axis=1, keepdims=True)
    x_norm = x_counts / np.maximum(lib, EPS) * float(target_sum)
    return np.log1p(x_norm).astype(np.float32, copy=False)

def _summarize_count_matrix(x_counts: np.ndarray) -> Dict[str, Any]:
    """Lightweight summary for pseudo raw/count-like matrix."""
    x = np.asarray(x_counts)
    lib = x.sum(axis=1)
    detected = (x > 0).sum(axis=1)
    total = x.shape[0] * x.shape[1]

    return {
        "n_obs": int(x.shape[0]),
        "n_vars": int(x.shape[1]),
        "zero_fraction": float(1.0 - float((x > 0).sum()) / float(total)),
        "library_sum_total": float(lib.sum()),
        "library_size_mean": float(np.mean(lib)),
        "library_size_median": float(np.median(lib)),
        "library_size_min": float(np.min(lib)),
        "library_size_max": float(np.max(lib)),
        "zero_rows": int((lib <= 0).sum()),
        "detected_genes_mean": float(np.mean(detected)),
        "detected_genes_median": float(np.median(detected)),
        "detected_genes_min": int(np.min(detected)),
        "detected_genes_max": int(np.max(detected)),
    }


def _binomial_downsample_dense_counts(
    x_counts: np.ndarray,
    capture_efficiency: float,
    rng: np.random.Generator,
    chunk_size: int = 512,
) -> np.ndarray:
    """Binomially downsample dense pseudo raw/count-like matrix in chunks.

    Downsampling is intentionally done before normalize_total + log1p.
    """
    p = float(capture_efficiency)
    if not (0.0 <= p <= 1.0):
        raise ValueError(f"pseudo_capture_efficiency must be in [0, 1], got {capture_efficiency}")

    x = np.asarray(x_counts)
    out = np.zeros_like(x, dtype=np.float32)

    if p == 1.0:
        return np.rint(np.maximum(x, 0)).astype(np.float32, copy=False)

    for start in range(0, x.shape[0], int(chunk_size)):
        end = min(start + int(chunk_size), x.shape[0])
        block = np.rint(np.maximum(x[start:end], 0)).astype(np.int64, copy=False)
        out[start:end] = rng.binomial(block, p).astype(np.float32, copy=False)

    return out



def _extract_raw_counts(adata_ref, use_layer: str = "counts") -> np.ndarray:
    if use_layer and use_layer in adata_ref.layers:
        x = adata_ref.layers[use_layer]
    else:
        x = adata_ref.X

    x = _to_dense(x).astype(np.float32, copy=False)

    # 如果输入不是 raw counts，而像 log 值，则尽量反推到非负 count-like。
    # 正常 scDesign3 reference 有 layers["counts"]，这里不会触发。
    finite = x[np.isfinite(x)]
    if finite.size > 0:
        non_integer_fraction = np.mean(np.abs(finite - np.round(finite)) > 1e-6)
        vmax = float(np.max(finite))
        if non_integer_fraction > 0.2 and vmax < 50.0:
            x = np.expm1(x)
            x[x < 0] = 0.0

    return x.astype(np.float32, copy=False)


def _build_type_indices(cell_types: np.ndarray, type_names: List[str]) -> Dict[str, np.ndarray]:
    out = {}
    for ct in type_names:
        idx = np.where(cell_types == ct)[0]
        out[ct] = idx
    return out


def _sample_sparse_counts(
    rng: np.random.Generator,
    active_type_ids: np.ndarray,
    n_cells_per_spot: int,
    alpha_sparse: float,
) -> np.ndarray:
    """
    给 sparse pseudo spot 生成每个 active type 抽到的 cell 数。

    强制每个 active type 至少 1 个 cell，避免 active=2/3 时又塌成 one-hot。
    """
    n_active = len(active_type_ids)
    counts = np.ones(n_active, dtype=np.int64)

    remain = int(n_cells_per_spot) - n_active
    if remain > 0:
        probs = rng.dirichlet(np.full(n_active, float(alpha_sparse), dtype=np.float64))
        extra = rng.multinomial(remain, probs)
        counts += extra

    return counts


def generate_pseudo_spots_v2_matched(
    adata_ref,
    cell_type_key: str = "cell_type",
    n_pseudo: int = 20000,
    n_cells_per_spot: int = 8,
    sparse_fraction: float = 0.3,
    alpha_sparse: float = 0.5,
    alpha_smooth: float = 2.5,
    sparse_min_active: int = 2,
    sparse_max_active: int = 3,
    smooth_min_active: int = 4,
    smooth_max_active: int = 8,
    cells_per_type_mean: int = 8,
    use_layer: str = "counts",
    target_sum: float = 1e4,
    min_cells_per_type: int = 25,
    poisson_noise_smooth: bool = True,
    pseudo_capture_efficiency: float = 1.0,
    pseudo_capture_seed: Optional[int] = None,
    seed: int = 42,
) -> MatchedPseudoSpotData:
    rng = np.random.default_rng(seed)

    if cell_type_key not in adata_ref.obs.columns:
        raise KeyError(
            f"Missing obs['{cell_type_key}']; available columns = {list(adata_ref.obs.columns)}"
        )

    raw_counts = _extract_raw_counts(adata_ref, use_layer=use_layer)

    cell_types_raw = adata_ref.obs[cell_type_key].astype(str).values
    counts_by_type = pd.Series(cell_types_raw).value_counts()

    type_names = [
        str(x)
        for x in sorted(counts_by_type.index.tolist())
        if int(counts_by_type.loc[x]) >= int(min_cells_per_type)
    ]

    if len(type_names) < 2:
        raise ValueError(
            f"Too few cell types after min_cells_per_type={min_cells_per_type}: {type_names}"
        )

    n_types = len(type_names)
    type_to_col = {ct: i for i, ct in enumerate(type_names)}
    type_indices = _build_type_indices(cell_types_raw, type_names)

    n_genes = adata_ref.n_vars
    X_counts = np.zeros((n_pseudo, n_genes), dtype=np.float32)
    P = np.zeros((n_pseudo, n_types), dtype=np.float32)

    obs_rows = []

    for i in range(n_pseudo):
        is_sparse = rng.random() < float(sparse_fraction)

        if is_sparse:
            min_active = max(2, int(sparse_min_active))
            max_active = min(int(sparse_max_active), n_types, int(n_cells_per_spot))
            if max_active < min_active:
                max_active = min_active

            n_active = int(rng.integers(min_active, max_active + 1))
            active_cols = rng.choice(n_types, size=n_active, replace=False)
            active_type_names = [type_names[j] for j in active_cols]

            sampled_counts = _sample_sparse_counts(
                rng=rng,
                active_type_ids=active_cols,
                n_cells_per_spot=n_cells_per_spot,
                alpha_sparse=alpha_sparse,
            )

            x = np.zeros(n_genes, dtype=np.float32)

            for ct, n_ct, col in zip(active_type_names, sampled_counts, active_cols):
                idx_pool = type_indices[ct]
                chosen = rng.choice(idx_pool, size=int(n_ct), replace=True)
                x += raw_counts[chosen].sum(axis=0).astype(np.float32)
                P[i, col] = float(n_ct) / float(n_cells_per_spot)

            mode = "sparse"
            label_mode = "sampled_counts"

        else:
            min_active = min(int(smooth_min_active), n_types)
            max_active = min(int(smooth_max_active), n_types)
            if max_active < min_active:
                max_active = min_active

            n_active = int(rng.integers(min_active, max_active + 1))
            active_cols = rng.choice(n_types, size=n_active, replace=False)
            weights = rng.dirichlet(np.full(n_active, float(alpha_smooth), dtype=np.float64))

            x = np.zeros(n_genes, dtype=np.float32)

            for col, w in zip(active_cols, weights):
                ct = type_names[col]
                idx_pool = type_indices[ct]
                chosen = rng.choice(idx_pool, size=int(cells_per_type_mean), replace=True)
                mean_counts = raw_counts[chosen].mean(axis=0).astype(np.float32)
                x += float(w) * mean_counts * float(n_cells_per_spot)
                P[i, col] = float(w)

            x[x < 0] = 0.0

            if poisson_noise_smooth:
                # count-like Poisson resampling，模拟 UMI sampling noise。
                x = rng.poisson(x).astype(np.float32)

            mode = "smooth"
            label_mode = "continuous_dirichlet"

        X_counts[i, :] = x

        obs_rows.append({
            "pseudo_id": f"pseudo_{i:06d}",
            "mixture_mode": mode,
            "label_mode": label_mode,
            "active_types": int((P[i] > 0).sum()),
            "max_proportion": float(P[i].max()),
        })

    # ------------------------------------------------------------
    # Optional pseudo-spot capture-efficiency downsampling.
    # This is the key step for capture-efficiency matched training:
    # pseudo raw/count-like matrix -> Binomial(counts, p) -> normalize+log1p.
    # ------------------------------------------------------------
    pseudo_capture_efficiency = float(pseudo_capture_efficiency)
    if not (0.0 <= pseudo_capture_efficiency <= 1.0):
        raise ValueError(
            f"pseudo_capture_efficiency must be in [0, 1], got {pseudo_capture_efficiency}"
        )

    pseudo_counts_before_capture = _summarize_count_matrix(X_counts)

    capture_seed_used = (
        int(pseudo_capture_seed)
        if pseudo_capture_seed is not None
        else int(seed) + 1000003
    )

    if pseudo_capture_efficiency < 1.0:
        capture_rng = np.random.default_rng(capture_seed_used)
        X_counts = _binomial_downsample_dense_counts(
            X_counts,
            capture_efficiency=pseudo_capture_efficiency,
            rng=capture_rng,
        )
        pseudo_capture_model = "binomial"
    else:
        X_counts = np.rint(np.maximum(X_counts, 0)).astype(np.float32, copy=False)
        pseudo_capture_model = "none"

    pseudo_counts_after_capture = _summarize_count_matrix(X_counts)

    X_log = _normalize_total_log1p_counts(X_counts, target_sum=target_sum)

    obs = pd.DataFrame(obs_rows)
    obs.index = obs["pseudo_id"].astype(str).values

    row_sums = P.sum(axis=1, keepdims=True)
    P = P / np.maximum(row_sums, EPS)

    params = {
        "n_pseudo": int(n_pseudo),
        "n_cells_per_spot": int(n_cells_per_spot),
        "sparse_fraction": float(sparse_fraction),
        "alpha_sparse": float(alpha_sparse),
        "alpha_smooth": float(alpha_smooth),
        "sparse_min_active": int(sparse_min_active),
        "sparse_max_active": int(sparse_max_active),
        "smooth_min_active": int(smooth_min_active),
        "smooth_max_active": int(smooth_max_active),
        "cells_per_type_mean": int(cells_per_type_mean),
        "use_layer": use_layer,
        "target_sum": float(target_sum),
        "min_cells_per_type": int(min_cells_per_type),
        "poisson_noise_smooth": bool(poisson_noise_smooth),
        "pseudo_capture_efficiency": float(pseudo_capture_efficiency),
        "pseudo_capture_seed": int(capture_seed_used),
        "pseudo_capture_downsampling_model": pseudo_capture_model,
        "pseudo_capture_downsampling_stage": "raw_counts_before_normalize_log1p",
        "pseudo_counts_before_capture": pseudo_counts_before_capture,
        "pseudo_counts_after_capture": pseudo_counts_after_capture,
        "seed": int(seed),
    }

    return MatchedPseudoSpotData(
        X=X_log.astype(np.float32, copy=False),
        proportions=P.astype(np.float32, copy=False),
        obs=obs,
        var_names=[str(x) for x in adata_ref.var_names],
        cell_type_names=type_names,
        params=params,
    )


def matched_pseudo_to_anndata(pseudo: MatchedPseudoSpotData) -> ad.AnnData:
    adata = ad.AnnData(
        X=pseudo.X,
        obs=pseudo.obs.copy(),
        var=pd.DataFrame(index=pd.Index(pseudo.var_names, name="gene")),
    )

    adata.obsm["proportions"] = pseudo.proportions.astype(np.float32, copy=False)
    adata.uns["cell_type_names"] = list(pseudo.cell_type_names)
    adata.uns["pseudo_params"] = dict(pseudo.params)

    return adata
