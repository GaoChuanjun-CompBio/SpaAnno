"""Checkpoint loading, gene alignment and calibrated inference from SpaAnno v2."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import pandas as pd
import scipy.sparse as sp
import torch

from .model_v2 import SpaAnnoV2Config, SpaAnnoV2TypeModule

EPS = 1e-8


def _to_dense(x) -> np.ndarray:
    if sp.issparse(x):
        return x.toarray()
    return np.asarray(x)


def _looks_log_transformed(x, max_sample: int = 200000) -> bool:
    if sp.issparse(x):
        data = x.data
    else:
        data = np.asarray(x).ravel()

    data = data[np.isfinite(data)]
    data = data[data > 0]

    if data.size == 0:
        return False

    if data.size > max_sample:
        rng = np.random.default_rng(0)
        data = rng.choice(data, size=max_sample, replace=False)

    non_integer_fraction = np.mean(np.abs(data - np.round(data)) > 1e-6)
    vmax = float(np.max(data))

    return bool(non_integer_fraction > 0.2 and vmax < 50.0)


def normalize_total_log1p(x: np.ndarray, target_sum: float = 1e4) -> np.ndarray:
    x = x.astype(np.float32, copy=False)
    lib = x.sum(axis=1, keepdims=True)
    x = x / np.maximum(lib, EPS) * float(target_sum)
    x = np.log1p(x)
    return x.astype(np.float32, copy=False)


def load_type_head_checkpoint(
    checkpoint_path: Path,
    device: torch.device,
) -> Tuple[SpaAnnoV2TypeModule, List[str], List[str], Dict[str, Any]]:
    if not checkpoint_path.exists():
        raise FileNotFoundError(f"Missing checkpoint: {checkpoint_path}")

    print(f"[INFO] Loading SpaAnno-v2 checkpoint: {checkpoint_path}")

    ckpt = torch.load(checkpoint_path, map_location=device, weights_only=True)

    cfg = ckpt.get("config", {})
    n_genes = int(cfg["n_genes"])
    n_types = int(cfg["n_types"])
    hidden_dim = int(cfg.get("hidden_dim", 256))
    dropout = float(cfg.get("dropout", 0.15))

    cell_type_names = [str(x) for x in ckpt["cell_type_names"]]
    var_names = [str(x) for x in ckpt["var_names"]]

    model_cfg = SpaAnnoV2Config(
        n_genes=n_genes,
        n_types=n_types,
        hidden_dim=hidden_dim,
        dropout=dropout,
        enable_type_head=True,
    )

    model = SpaAnnoV2TypeModule(model_cfg).to(device)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()

    print(f"[INFO] checkpoint n_genes = {n_genes}")
    print(f"[INFO] checkpoint n_types = {n_types}")
    print(f"[INFO] hidden_dim         = {hidden_dim}")
    print(f"[INFO] best_epoch        = {ckpt.get('best_epoch')}")
    print(f"[INFO] best_val_loss     = {ckpt.get('best_val_loss')}")

    return model, cell_type_names, var_names, ckpt


def prepare_st_matrix_for_v2(
    adata_st,
    checkpoint_var_names: List[str],
    input_transform: str = "auto",
    target_sum: float = 1e4,
) -> Tuple[np.ndarray, Dict[str, Any]]:
    """
    按 checkpoint var_names 对齐 ST query genes。

    缺失基因填 0。
    """
    st_genes = pd.Index(adata_st.var_names.astype(str))
    ckpt_genes = pd.Index([str(x) for x in checkpoint_var_names])

    common = ckpt_genes.intersection(st_genes)
    missing = ckpt_genes.difference(st_genes)

    print(f"[INFO] checkpoint genes = {len(ckpt_genes)}")
    print(f"[INFO] ST genes         = {len(st_genes)}")
    print(f"[INFO] common genes     = {len(common)}")
    print(f"[INFO] missing genes    = {len(missing)}")

    if len(common) == 0:
        raise ValueError("No common genes between checkpoint and ST query.")

    x_out = np.zeros((adata_st.n_obs, len(ckpt_genes)), dtype=np.float32)

    st_common = adata_st[:, common].copy()

    if input_transform == "log":
        x_common = _to_dense(st_common.X).astype(np.float32)
        transform_used = "log_direct"

    elif input_transform == "raw_counts":
        if "counts" in st_common.layers:
            x_raw = _to_dense(st_common.layers["counts"]).astype(np.float32)
            source = "layers['counts']"
        else:
            x_raw = _to_dense(st_common.X).astype(np.float32)
            source = "X"

        x_common = normalize_total_log1p(x_raw, target_sum=target_sum)
        transform_used = "raw_counts_normalize_total_log1p_from_" + source

    elif input_transform == "auto":
        if "counts" in st_common.layers:
            x_raw = _to_dense(st_common.layers["counts"]).astype(np.float32)
            x_common = normalize_total_log1p(x_raw, target_sum=target_sum)
            transform_used = "auto_layers_counts_normalize_total_log1p"
        elif "log1p" in adata_st.uns or _looks_log_transformed(st_common.X):
            x_common = _to_dense(st_common.X).astype(np.float32)
            transform_used = "auto_detected_log_use_X_direct"
        else:
            x_raw = _to_dense(st_common.X).astype(np.float32)
            x_common = normalize_total_log1p(x_raw, target_sum=target_sum)
            transform_used = "auto_detected_raw_normalize_total_log1p"

    else:
        raise ValueError(f"Unknown input_transform: {input_transform}")

    common_pos = ckpt_genes.get_indexer(common)
    x_out[:, common_pos] = x_common.astype(np.float32)

    if not np.all(np.isfinite(x_out)):
        raise FloatingPointError("Prepared ST matrix contains NaN or inf.")

    manifest = {
        "checkpoint_genes": int(len(ckpt_genes)),
        "st_genes": int(len(st_genes)),
        "common_genes": int(len(common)),
        "missing_genes": int(len(missing)),
        "missing_gene_examples": [str(x) for x in missing[:20]],
        "input_transform": input_transform,
        "transform_used": transform_used,
        "target_sum": float(target_sum),
    }

    return x_out, manifest


@torch.no_grad()
def predict_logits(
    model: SpaAnnoV2TypeModule,
    x: np.ndarray,
    batch_size: int,
    device: torch.device,
) -> np.ndarray:
    model.eval()
    logits_all = []

    for start in range(0, x.shape[0], batch_size):
        end = min(start + batch_size, x.shape[0])
        xb = torch.tensor(x[start:end], dtype=torch.float32, device=device)
        out = model.forward_pseudo(xb)
        logits_all.append(out["type_logits"].detach().cpu().numpy())

    return np.vstack(logits_all).astype(np.float32)


def softmax_temperature(logits: np.ndarray, temperature: float) -> np.ndarray:
    z = logits.astype(np.float64) / float(temperature)
    z = z - z.max(axis=1, keepdims=True)
    exp_z = np.exp(z)
    p = exp_z / np.maximum(exp_z.sum(axis=1, keepdims=True), EPS)
    return p.astype(np.float32)
