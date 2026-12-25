"""Reconstruct spatial gene expression or estimate cell-type composition."""

from __future__ import annotations

import argparse
from contextlib import contextmanager
import json
from pathlib import Path
import tempfile

import anndata as ad
import numpy as np
import pandas as pd
import torch

from .inference import (
    load_type_head_checkpoint,
    predict_logits,
    prepare_st_matrix_for_v2,
    softmax_temperature,
)
from .training import train
from . import devices


@contextmanager
def new_output(path: Path):
    """Stage output beside its destination; a failed run leaves no incomplete model."""
    if path.exists():
        raise FileExistsError(f"Choose a new output directory: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".spaanno-", dir=path.parent) as temp:
        stage = Path(temp) / "result"
        stage.mkdir()
        yield stage
        if path.exists():
            raise FileExistsError(f"Another run created {path}")
        stage.rename(path)


def predict(args, output: Path) -> None:
    _, report = devices.execute(getattr(args, "device", "auto"), 'predict',
                                lambda: _predict(args, output))
    (output / 'execution.json').write_text(json.dumps(report, indent=2), encoding='utf-8')


def _predict(args, output: Path) -> None:
    query = ad.read_h5ad(args.query)
    if not query.n_obs or not query.obs_names.is_unique or not query.var_names.is_unique:
        raise ValueError("The query needs observations and unique spot and gene identifiers.")
    if args.spatial_key:
        if args.spatial_key not in query.obsm:
            raise KeyError(f"Query coordinates are missing from obsm[{args.spatial_key!r}].")
        coords = np.asarray(query.obsm[args.spatial_key])
        if coords.shape != (query.n_obs, 2) or not np.isfinite(coords).all():
            raise ValueError("Expected finite x/y coordinates for each query observation.")
        if len(np.unique(coords, axis=0)) != len(coords):
            raise ValueError("Use one slice with unique spot coordinates per spatial run.")
        if not 1 <= args.neighbors < query.n_obs:
            raise ValueError("The number of neighbors must be positive and smaller than the spot count.")

    device = torch.device('cuda' if devices.current() == 'cuda' else 'cpu')
    model, names, genes, checkpoint = load_type_head_checkpoint(args.checkpoint, device)
    if len(set(names)) != len(names) or len(set(genes)) != len(genes):
        raise ValueError("Checkpoint type names and gene names must be unique.")
    inputs, details = prepare_st_matrix_for_v2(
        query, genes, input_transform=args.input_transform, target_sum=checkpoint.get("target_sum", 10000.0)
    )
    if devices.current() == 'directml':
        from .dml_infer import predict_logits as infer
        logits = infer(model, inputs, args.batch_size)
    else:
        logits = predict_logits(model, inputs, args.batch_size, device)
        devices.note('annotation.inference', backend=device.type, rows=len(inputs))
    probs = softmax_temperature(logits, args.temperature)
    if not np.isfinite(probs).all():
        raise ValueError("The checkpoint produced non-finite predictions.")
    table = pd.DataFrame(probs, index=query.obs_names, columns=names)
    table.to_csv(output / "proportions.csv", index_label="spot")
    manifest = {
        "spots": query.n_obs,
        "types": names,
        "temperature": args.temperature,
        "input": details,
        "spatial": None,
    }
    if args.spatial_key:
        from .spatial import spatial_post_smooth

        corrected = spatial_post_smooth(table, coords, args.neighbors, args.alpha, args.iterations)
        corrected.to_csv(output / "spatial_proportions.csv", index_label="spot")
        manifest["spatial"] = {
            "coordinate_key": args.spatial_key,
            "neighbors": args.neighbors,
            "alpha": args.alpha,
            "iterations": args.iterations,
        }
    (output / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")


def parser() -> argparse.ArgumentParser:
    from . import __version__
    from . import annotation, enhancement

    app = argparse.ArgumentParser(prog="spaanno", description=__doc__)
    app.add_argument("--version", action="version", version=f"SpaAnno {__version__}")
    commands = app.add_subparsers(dest="command", required=True)
    diagnostic = commands.add_parser("doctor", help="Probe CUDA, DirectML and CPU with real matrix operations.")
    diagnostic.set_defaults(paper_run=lambda _: print(json.dumps(devices.inspect_devices(), indent=2)))
    for name, module, summary in (
        ("annotate", annotation, "Estimate cell-type fractions for an unlabeled spatial sample."),
        ("enhance", enhancement, "Reconstruct spatial gene expression from a single-cell reference."),
    ):
        command = commands.add_parser(name, help=summary, description=summary)
        module.add_arguments(command)
        command.set_defaults(paper_run=module.run)
    fit = commands.add_parser("train", help="Learn proportions from labelled single-cell expression.")
    fit.add_argument("--reference", type=Path, required=True, help="Labelled single-cell reference (.h5ad).")
    fit.add_argument("--query", type=Path, help="Optional query .h5ad for gene intersection before training.")
    fit.add_argument("--cell-type-key", default="cell_type", help="Column in reference.obs with cell types.")
    fit.add_argument("--use-layer", default="counts", help="Reference count layer; counts falls back to X.")
    fit.add_argument("--n-pseudo", type=int, default=20000)
    fit.add_argument("--n-cells-per-spot", type=int, default=8)
    fit.add_argument("--sparse-fraction", type=float, default=0.5)
    fit.add_argument("--alpha-sparse", type=float, default=0.2)
    fit.add_argument("--alpha-smooth", type=float, default=1.0)
    fit.add_argument("--sparse-min-active", type=int, default=2)
    fit.add_argument("--sparse-max-active", type=int, default=3)
    fit.add_argument("--smooth-min-active", type=int, default=4)
    fit.add_argument("--smooth-max-active", type=int, default=8)
    fit.add_argument("--cells-per-type-mean", type=int, default=8)
    fit.add_argument("--poisson-noise-smooth", action=argparse.BooleanOptionalAction, default=True)
    fit.add_argument("--min-cells-per-type", type=int, default=25)
    fit.add_argument("--target-sum", type=float, default=1e4)
    fit.add_argument("--hidden-dim", type=int, default=256)
    fit.add_argument("--dropout", type=float, default=0.15)
    fit.add_argument("--epochs", type=int, default=150)
    fit.add_argument("--lr", type=float, default=1e-3)
    fit.add_argument("--weight-decay", type=float, default=1e-4)
    fit.add_argument("--val-fraction", type=float, default=0.2)
    fit.add_argument("--patience", type=int, default=25)
    fit.add_argument("--grad-clip", type=float, default=5.0)
    fit.add_argument("--lambda-l1", type=float, default=1.0)
    fit.add_argument("--lambda-jsd", type=float, default=1.0)
    fit.add_argument("--lambda-kl", type=float, default=0.5)
    fit.add_argument("--seed", type=int, default=42)

    infer = commands.add_parser("predict", help="Estimate cell-type proportions in a spatial query.")
    infer.add_argument("--query", type=Path, required=True)
    infer.add_argument("--checkpoint", type=Path, required=True)
    infer.add_argument("--input-transform", choices=["auto", "raw_counts", "log"], default="auto")
    infer.add_argument("--temperature", type=float, required=True, help="Positive temperature for output logits.")
    infer.add_argument("--spatial-key", help="Optional obsm key containing x/y coordinates on one tissue slice.")
    infer.add_argument("--neighbors", type=int, default=6)
    infer.add_argument("--alpha", type=float, default=0.2)
    infer.add_argument("--iterations", type=int, default=1)
    for command in (fit, infer):
        command.add_argument("--device", "--backend", choices=devices.OPTIONS, default="auto")
        command.add_argument("--batch-size", type=int, default=512)
        command.add_argument("--out-dir", type=Path, required=True, help="New output directory.")
    return app


def main(argv=None) -> None:
    with devices.cli_events():
        _dispatch(argv)


def _dispatch(argv=None) -> None:
    app = parser()
    args = app.parse_args(argv)
    if hasattr(args, "paper_run"):
        args.paper_run(args)
        return
    if args.batch_size < 1:
        app.error("--batch-size must be positive.")
    if args.command == "train":
        if not 0 < args.val_fraction < 1 or not 0 < round(args.n_pseudo * args.val_fraction) < args.n_pseudo:
            app.error("Training and validation both require at least one pseudo-spot.")
        positive = (args.epochs, args.patience, args.min_cells_per_type, args.hidden_dim,
                    args.target_sum, args.lr, args.grad_clip, args.alpha_sparse,
                    args.alpha_smooth, args.cells_per_type_mean)
        if not all(np.isfinite(v) and v > 0 for v in positive):
            app.error("Epoch, cell and layer counts, learning rate and sampling concentrations must be positive.")
        if not 0 <= args.sparse_fraction <= 1 or not 0 <= args.dropout < 1:
            app.error("Invalid mixture fraction or dropout probability.")
        if not 1 <= args.sparse_min_active <= args.sparse_max_active <= args.n_cells_per_spot:
            app.error("Sparse active type limits must be ordered within the number of sampled cells.")
        if not 1 <= args.smooth_min_active <= args.smooth_max_active:
            app.error("Smooth active type limits must be positive and ordered.")
        if min(args.lambda_l1, args.lambda_kl, args.lambda_jsd, args.weight_decay) < 0:
            app.error("Loss weights and weight decay must be nonnegative.")
    else:
        if not np.isfinite(args.temperature) or args.temperature <= 0:
            app.error("--temperature must be finite and positive.")
        if not 0 <= args.alpha <= 1 or args.iterations < 1:
            app.error("Spatial smoothing requires 0 <= alpha <= 1 and a positive iteration count.")
    with new_output(args.out_dir) as output:
        if args.command == "train":
            train(args, output)
        else:
            predict(args, output)
    print(f"Results: {args.out_dir}")


if __name__ == "__main__":
    main()
