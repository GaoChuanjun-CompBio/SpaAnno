"""Cell-type composition from reference mixtures and optional annotated spatial donors."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd
import torch
from threadpoolctl import threadpool_limits

from .inputs import align, read_counts
from .donors import integrate, spatial_parts
from .reference import reference_prediction
from .external import predict_external, optional_locations
from .. import devices


def add_arguments(parser):
    parser.add_argument("--backend", "--device", choices=devices.OPTIONS, default="auto",
                        help="Neural training device (auto: CUDA, DirectML, CPU).")
    parser.add_argument("--reference", type=Path, required=True, help="Labelled reference cells, H5AD")
    parser.add_argument("--query", type=Path, required=True, help="Target spots or grids, H5AD")
    parser.add_argument("--output", type=Path, required=True, help="New output directory")
    parser.add_argument("--label-key", default="cell_type", help="Reference obs column containing cell type")
    parser.add_argument("--reference-layer", default="counts", help="Raw reference count layer or X")
    parser.add_argument("--query-layer", default="counts", help="Raw query count layer or X")
    parser.add_argument("--reference-calibration", default="auto",
                        choices=("auto", "frequency", "expression"),
                        help="External references: detect potential quotas, use reference frequencies "
                             "directly or calibrate on unlabeled expression alone.")
    parser.add_argument("--reference-matching", default="adaptive", choices=("adaptive", "legacy"),
                        help="For external references, account for composition differences or use raw-gap legacy matching.")
    parser.add_argument("--spatial-donors", action="store_true", help="Use independent spatial training donors")
    parser.add_argument("--donor-key", default="donor", help="Training donor column in reference obs")
    parser.add_argument("--section-key", default="section", help="Section column for both spatial donor inputs")
    parser.add_argument("--grid-width", type=float, help="Source physical length per target grid side")
    parser.add_argument("--max-training-grids", type=int, help="Optional per-donor cap at each of four grid origins. No cap by default.")


def run(args):
    return devices.execute(getattr(args, 'backend', 'auto'), 'annotate', lambda: _run(args))[0]


def _run(args):
    if args.reference.resolve() == args.query.resolve():
        raise ValueError("Use distinct reference and target files")
    out = Path(args.output)
    if out.exists():
        raise FileExistsError(f"Output directory already exists: {out}")
    if args.grid_width is not None and not args.spatial_donors:
        raise ValueError("--grid-width requires --spatial-donors")
    mode = args.spatial_donors
    chosen = getattr(args, "reference_calibration", "auto")
    matching = getattr(args, "reference_matching", "adaptive")
    if mode and matching != "adaptive":
        raise ValueError("--reference-matching legacy is only for external references.")
    if mode and chosen != "auto":
        raise ValueError("--reference-calibration is only for external references.")
    grid_limit = getattr(args, "max_training_grids", None)
    if grid_limit is not None and not mode:
        raise ValueError("--max-training-grids requires --spatial-donors")
    ref = read_counts(args.reference, args.reference_layer, args.label_key, mode,
                      args.donor_key if mode else None, args.section_key)
    target = read_counts(args.query, args.query_layer, spatial=mode, section_key=args.section_key)
    torch.set_num_threads(1)
    with threadpool_limits(limits=1):
        if mode:
            r, q, genes, sel, populations = align(ref, target, True)
            classes = list(populations)
            parts = spatial_parts(ref, target, r, q, classes, args.grid_width, grid_limit)
            prior = np.array([np.sum(ref.labels == k) for k in classes]
                             + [np.sum(~np.isin(ref.labels, classes))], dtype=float)
            baseline, info = reference_prediction(r[sel], ref.labels[sel], genes, q, target.rows, prior, True)
            fractions, fit = integrate(baseline, target.rows, classes, parts)
            info.update(fit)
            info.update(max_training_grids=grid_limit, grid_width=args.grid_width)
            info.update(shared_genes=len(genes), selected_reference_cells=len(sel))
        else:
            xy, sections = optional_locations(args.query, args.section_key, len(target.rows))
            fractions, info = predict_external(ref, target, xy, sections,
                                                reference_calibration=chosen,
                                                reference_matching=matching)
    values = fractions.to_numpy()
    if not np.isfinite(values).all() or np.min(values) < 0 or not np.allclose(values.sum(1), 1, rtol=0, atol=1e-6):
        raise ArithmeticError("Predicted fractions failed finite, nonnegative or sum-to-one checks")
    annotations = pd.DataFrame({"dominant_type": fractions.idxmax(axis=1),
                                "dominant_fraction": fractions.max(axis=1)})
    out.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=out.parent) as temp:
        staged = Path(temp) / "result"
        staged.mkdir()
        fractions.to_csv(staged / "fractions.csv", index_label="spot")
        annotations.to_csv(staged / "annotations.csv", index_label="spot")
        info.update({"route": "spatial-donors" if mode else "external-reference", "spots": len(fractions),
                     "classes": list(fractions.columns)})
        info['execution'] = devices.receipt()
        (staged / "run.json").write_text(json.dumps(info, indent=2, ensure_ascii=False), encoding="utf-8")
        staged.rename(out)
    print(f"Wrote {len(fractions)} spot annotations to {out}")
