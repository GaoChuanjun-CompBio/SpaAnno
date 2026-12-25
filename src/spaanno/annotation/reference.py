"""Frozen reference mixture training, marker evidence and reference prior adjustment."""
from argparse import Namespace
from pathlib import Path
from tempfile import TemporaryDirectory

import anndata as ad
import numpy as np
import pandas as pd
import torch
from .. import devices

from ..inference import load_type_head_checkpoint, prepare_st_matrix_for_v2, predict_logits, softmax_temperature
from ..training import train
from . import evidence


def reference_prediction(ref, names, genes, query, spots, prior, donor_mode, *,
                         calibrate=True, minimum_cells=25, backend="auto"):
    if not devices.active():
        (prediction, info), report = devices.execute(backend, "reference-training",
            lambda: reference_prediction(ref, names, genes, query, spots, prior, donor_mode,
                                         calibrate=calibrate, minimum_cells=minimum_cells))
        info['execution'] = report
        return prediction, info
    classes = sorted(set(names))
    cfg = Namespace(
        reference=None, query=None, cell_type_key="cell_type", use_layer="counts",
        n_pseudo=30000, n_cells_per_spot=8, sparse_fraction=.5, alpha_sparse=.2,
        alpha_smooth=1., sparse_min_active=2, sparse_max_active=3,
        smooth_min_active=4, smooth_max_active=8, cells_per_type_mean=8,
        poisson_noise_smooth=True, target_sum=10000., min_cells_per_type=minimum_cells,
        seed=42, val_fraction=.2, device=devices.current(), hidden_dim=256, dropout=.15,
        epochs=100, batch_size=512, lr=.001, weight_decay=.0001, patience=15,
        grad_clip=5., lambda_l1=1., lambda_jsd=1., lambda_kl=.5,
    )
    var = pd.DataFrame(index=genes)
    obs = pd.DataFrame({"cell_type": names}, index=[f"r{i}" for i in range(len(names))])
    reference = ad.AnnData(ref, obs=obs, var=var)
    spatial = ad.AnnData(query, obs=pd.DataFrame(index=spots), var=var)
    reference.layers["counts"] = reference.X
    spatial.layers["counts"] = spatial.X
    with TemporaryDirectory(prefix="spaanno-fit-") as temp:
        folder = Path(temp)
        cfg.reference = folder / "ref.h5ad"
        reference.write_h5ad(cfg.reference)
        train(cfg, folder)
        device = torch.device("cpu")
        model, model_classes, model_genes, checkpoint = load_type_head_checkpoint(folder / "type_head_pretrained.pt", device)
        if classes != model_classes or genes.tolist() != model_genes:
            raise ValueError("Trained type/gene axis differs from the aligned reference")
        x, _ = prepare_st_matrix_for_v2(spatial, model_genes, input_transform="raw_counts")
        native = softmax_temperature(predict_logits(model, x, 64, device), 1.2)
    ref_log = evidence.normalized_log(ref)
    profiles = np.stack([np.asarray(ref_log[names == k].mean(0)).ravel() for k in classes])
    hybrid, _, diagnostic = evidence.predict(native, profiles, query.toarray())
    if donor_mode:
        hybrid = np.column_stack([hybrid, np.zeros(len(hybrid))])
    if not calibrate and donor_mode:
        raise ValueError("External reference calibration does not apply to spatial donors.")
    calibration = evidence.correct(hybrid, prior / prior.sum(), .5) if calibrate else hybrid
    return calibration, {**diagnostic, "best_epoch": int(checkpoint["best_epoch"])}
