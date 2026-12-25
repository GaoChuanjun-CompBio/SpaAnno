"""Train the matched pseudo-spot expression model on a labelled reference."""

from __future__ import annotations

import json
import time
from . import devices
from pathlib import Path
import random
from typing import Dict, Tuple

import anndata as ad
import numpy as np
import pandas as pd
import scipy.sparse as sp
import torch
from torch.utils.data import DataLoader, TensorDataset

from .model_v2 import SpaAnnoV2Config, SpaAnnoV2TypeModule
from .losses_v2 import safe_normalize_probs, summarize_proportion_metrics, supervised_pseudo_loss
from .pseudo_spot_v2_matched import generate_pseudo_spots_v2_matched

def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def split_train_val(
    X: np.ndarray,
    P: np.ndarray,
    obs: pd.DataFrame,
    val_fraction: float,
    seed: int,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, pd.DataFrame, pd.DataFrame]:
    n = X.shape[0]
    rng = np.random.default_rng(seed)
    idx = rng.permutation(n)

    n_val = int(round(n * val_fraction))
    val_idx = idx[:n_val]
    train_idx = idx[n_val:]

    X_train = torch.tensor(X[train_idx], dtype=torch.float32)
    P_train = torch.tensor(P[train_idx], dtype=torch.float32)
    X_val = torch.tensor(X[val_idx], dtype=torch.float32)
    P_val = torch.tensor(P[val_idx], dtype=torch.float32)

    obs_train = obs.iloc[train_idx].copy()
    obs_val = obs.iloc[val_idx].copy()

    return X_train, P_train, X_val, P_val, obs_train, obs_val


@torch.no_grad()
def evaluate_model(
    model: SpaAnnoV2TypeModule,
    X: torch.Tensor,
    P: torch.Tensor,
    device: torch.device,
) -> Tuple[Dict[str, float], np.ndarray]:
    model.eval()

    X = X.to(device)
    P = P.to(device)

    out = model.forward_pseudo(X)
    pred = safe_normalize_probs(out["type_probs"])

    metrics = summarize_proportion_metrics(pred, P)
    return metrics, pred.detach().cpu().numpy()


def train(args, out_dir: Path) -> None:
    """Write the best validation checkpoint and its pseudo-mixture training history."""
    if devices.active():
        return _train(args, out_dir)
    _, report = devices.execute(getattr(args, "device", "auto"), "train",
                                lambda: _train(args, out_dir))
    (out_dir / "execution.json").write_text(json.dumps(report, indent=2), encoding="utf-8")


def _train(args, out_dir):
    set_seed(args.seed)
    ref = ad.read_h5ad(args.reference)
    if not ref.var_names.is_unique:
        raise ValueError("Reference gene names must be unique.")
    if args.cell_type_key not in ref.obs or ref.obs[args.cell_type_key].isna().any():
        raise ValueError("Reference cells must have nonmissing type labels in obs[cell_type_key].")
    # The original matched protocol selects shared genes before generating mixtures.
    if args.query is not None:
        query = ad.read_h5ad(args.query, backed="r")
        try:
            if not query.var_names.is_unique:
                raise ValueError("Query gene names must be unique.")
            genes = ref.var_names.intersection(query.var_names)
        finally:
            query.file.close()
        if not len(genes):
            raise ValueError("Reference and query have no shared genes.")
        ref = ref[:, genes].copy()
    if args.use_layer not in ("counts", "X") and args.use_layer not in ref.layers:
        raise ValueError(f"Reference layer {args.use_layer!r} is missing.")
    layer = None if args.use_layer == "X" else args.use_layer
    mat = ref.layers[layer] if layer in ref.layers else ref.X
    values = mat.data if sp.issparse(mat) else np.asarray(mat)
    if not np.isfinite(values).all() or (values < 0).any():
        raise ValueError("Reference expression must be finite and nonnegative.")
    pseudo = generate_pseudo_spots_v2_matched(
        adata_ref=ref,
        cell_type_key=args.cell_type_key,
        n_pseudo=args.n_pseudo,
        n_cells_per_spot=args.n_cells_per_spot,
        sparse_fraction=args.sparse_fraction,
        alpha_sparse=args.alpha_sparse,
        alpha_smooth=args.alpha_smooth,
        use_layer=layer or "",
        target_sum=args.target_sum,
        min_cells_per_type=args.min_cells_per_type,
        seed=args.seed,
        sparse_min_active=args.sparse_min_active,
        sparse_max_active=args.sparse_max_active,
        smooth_min_active=args.smooth_min_active,
        smooth_max_active=args.smooth_max_active,
        cells_per_type_mean=args.cells_per_type_mean,
        poisson_noise_smooth=args.poisson_noise_smooth,
    )
    X, P = pseudo.X, pseudo.proportions
    X_train, P_train, X_val, P_val, obs_train, obs_val = split_train_val(
        X=X,
        P=P,
        obs=pseudo.obs,
        val_fraction=args.val_fraction,
        seed=args.seed,
    )

    print("\n===== Train/val split =====")
    print(f"[INFO] train = {X_train.shape[0]}")
    print(f"[INFO] val   = {X_val.shape[0]}")

    route = devices.current()
    device = torch.device('cuda' if route == 'cuda' else 'cpu')
    print(f"[INFO] training backend = {route}")
    start = time.perf_counter()

    config = SpaAnnoV2Config(
        n_genes=X.shape[1],
        n_types=P.shape[1],
        hidden_dim=args.hidden_dim,
        dropout=args.dropout,
        enable_type_head=True,
        lambda_sup_pseudo=1.0,
        lambda_consistency=0.05,
        lambda_entropy=0.0,
        lambda_dec=0.0,
    )

    model = SpaAnnoV2TypeModule(config)
    engine = None
    if route == 'cuda':
        from .gpu_heads import sync_dropout
        model = sync_dropout(model).to(device)
        X_train = X_train.to(device)
        P_train = P_train.to(device)
        X_val = X_val.to(device)
        P_val = P_val.to(device)
    elif route == 'directml':
        from .dml_step import Engine
        engine = Engine(model, 'shifted', X_train, P_train, args.batch_size,
                        lambdas=(args.lambda_l1, args.lambda_jsd, args.lambda_kl),
                        clip=args.grad_clip)
        prev_total = 0.

    train_loader = DataLoader(
        TensorDataset(X_train, P_train) if route == 'cpu' else range(len(X_train)),
        batch_size=args.batch_size,
        shuffle=True,
        drop_last=False,
    )

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=args.lr,
        weight_decay=args.weight_decay,
        **({'foreach': False} if route == 'cuda' else {}),
    )

    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer,
        mode="min",
        factor=0.5,
        patience=8,
        min_lr=1e-5,
    )

    best_val_loss = float("inf")
    best_epoch = -1
    best_state = None
    patience_counter = 0
    history = []

    print("\n===== Training =====")

    for epoch in range(1, args.epochs + 1):
        model.train()
        batch_losses = []

        for batch in train_loader:
            if route == 'directml':
                engine.update(batch, optimizer.param_groups[0]['lr'], args.weight_decay)
                continue
            if route == 'cuda':
                idx = batch.to(device)
                xb, pb = X_train.index_select(0, idx), P_train.index_select(0, idx)
            else:
                xb, pb = batch

            out = model.forward_pseudo(xb)
            pred = out["type_probs"]

            loss_dict = supervised_pseudo_loss(
                pred,
                pb,
                lambda_l1=args.lambda_l1,
                lambda_jsd=args.lambda_jsd,
                lambda_kl=args.lambda_kl,
            )

            loss = loss_dict["loss"]

            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=args.grad_clip)
            optimizer.step()

            batch_losses.append(loss.detach() if route == 'cuda' else float(loss.detach().cpu()))

        if engine is not None:
            total = engine.sync()
            train_loss = (total - prev_total) / len(train_loader)
            prev_total = total
        elif route == 'cuda':
            train_loss = torch.stack(batch_losses).double().mean().item()
        else:
            train_loss = float(np.mean(batch_losses))

        model.eval()
        with torch.no_grad():
            Xv = X_val.to(device)
            Pv = P_val.to(device)
            out_v = model.forward_pseudo(Xv)
            pred_v = out_v["type_probs"]

            val_loss_dict = supervised_pseudo_loss(
                pred_v,
                Pv,
                lambda_l1=args.lambda_l1,
                lambda_jsd=args.lambda_jsd,
                lambda_kl=args.lambda_kl,
            )
            val_loss = float(val_loss_dict["loss"].detach().cpu())
            if route != 'cpu' and not (np.isfinite(val_loss) and np.isfinite(train_loss)):
                raise devices.DeviceError(f'Non-finite training loss on {route}')

        scheduler.step(val_loss)

        improved = val_loss < best_val_loss - 1e-6
        if improved:
            best_val_loss = val_loss
            best_epoch = epoch
            best_state = {
                k: v.detach().cpu().clone()
                for k, v in model.state_dict().items()
            }
            patience_counter = 0
        else:
            patience_counter += 1

        if epoch == 1 or epoch % 10 == 0 or epoch == args.epochs:
            val_metrics, _ = evaluate_model(model, X_val, P_val, device)

            print(
                f"Epoch {epoch:03d} | "
                f"train_loss={train_loss:.5f} | "
                f"val_loss={val_loss:.5f} | "
                f"rmse={val_metrics['rmse']:.4f} | "
                f"jsd={val_metrics['jsd']:.4f} | "
                f"pearson={val_metrics['pearson_flat']:.4f} | "
                f"ccc={val_metrics['ccc_flat']:.4f} | "
                f"pred_max={val_metrics['pred_max_mean']:.4f} | "
                f"target_max={val_metrics['target_max_mean']:.4f}"
            )

        history.append({
            "epoch": epoch,
            "train_loss": train_loss,
            "val_loss": val_loss,
            "lr": float(optimizer.param_groups[0]["lr"]),
            "best_val_loss": best_val_loss,
            "best_epoch": best_epoch,
        })

        if patience_counter >= args.patience:
            print(
                f"[INFO] Early stopping at epoch {epoch}; "
                f"best_epoch={best_epoch}, best_val_loss={best_val_loss:.6f}"
            )
            break

    if best_state is not None:
        model.load_state_dict(best_state)
        print(f"[INFO] Restored best model from epoch {best_epoch}")

    if best_state is None:
        raise ValueError("Training produced no finite validation loss.")
    devices.note('annotation.shifted', backend=route, steps=len(history)*len(train_loader),
                 batch=args.batch_size, epochs=len(history), best_epoch=int(best_epoch),
                 inputs=int(X.shape[1]), elapsed_s=round(time.perf_counter()-start, 6))
    checkpoint_path = out_dir / "type_head_pretrained.pt"
    history_path = out_dir / "training_history.csv"
    checkpoint = {
        "model_state_dict": model.cpu().state_dict(),
        "config": {
            "n_genes": config.n_genes,
            "n_types": config.n_types,
            "hidden_dim": config.hidden_dim,
            "dropout": config.dropout,
            "enable_type_head": config.enable_type_head,
        },
        "cell_type_names": list(pseudo.cell_type_names),
        "var_names": [str(x) for x in pseudo.var_names],
        "best_epoch": int(best_epoch),
        "best_val_loss": float(best_val_loss),
        "target_sum": args.target_sum,
        "stage": "type_head_pretraining",
    }

    torch.save(checkpoint, checkpoint_path)

    pd.DataFrame(history).to_csv(history_path, index=False)

    config = {k: v for k, v in vars(args).items() if k not in ("reference", "query", "out_dir", "command")}
    (out_dir / "training_config.json").write_text(json.dumps(config, indent=2), encoding="utf-8")
