"""Reference projection and within-section residual correction for spatial RNA."""

import os
from pathlib import Path
from tempfile import TemporaryDirectory


def add_arguments(parser):
    parser.add_argument("--reference", type=Path, required=True, help="Labelled cell-by-gene .h5ad")
    parser.add_argument("--query", type=Path, required=True, help="Spatial spot-by-gene .h5ad")
    parser.add_argument("--output", type=Path, required=True, help="New .h5ad output path")
    parser.add_argument("--cell-type-key", default="cell_type", help="Reference obs column of type labels")
    parser.add_argument("--spatial-key", default="spatial", help="Query obsm key with physical x, y")
    parser.add_argument("--section-key", help="Query obs column identifying independent tissue sections")
    parser.add_argument("--fold-key", help="Query obs mask fold. Score held-out non-fit genes using other folds.")
    units = parser.add_mutually_exclusive_group(required=True)
    units.add_argument("--cells-per-spot-key", help="Query obs column of positive measured cell counts per spot")
    units.add_argument("--per-cell", action="store_true", help="Query observations already in molecules per cell")
    units.add_argument("--projection-only", action="store_true", help="Use reference baseline only")
    parser.add_argument("--genes", nargs="+", help="Output genes in the reference (default: all; masked: non-fit)")
    parser.add_argument("--reference-layer", help="Default: counts layer if present, else X. Set X explicitly to override.")
    parser.add_argument("--query-layer", help="Default: counts layer if present, else X. Set X explicitly to override.")
    parser.add_argument("--fit-genes", nargs="+", help="Optional shared genes to use for fitting, in order")
    parser.add_argument("--backend", "--device", choices=("auto", "cpu", "fast-cpu", "cuda", "directml"),
                        default="auto", help="Mapping and recovery backend (auto: CUDA, DirectML, CPU).")
    parser.add_argument("--epochs", type=int, help="Deprecated. Accepted for compatibility, no effect.")
    parser.add_argument("--n-hvgs", type=int, default=256, help="Reference HVGs requested (default: 256)")
    parser.add_argument("--max-cells-per-type", type=int, default=12, help="Maximum reference cells per type (default: 12)")


def run(args):
    import anndata as ad
    if args.output.exists():
        raise FileExistsError(f"Output already exists: {args.output}")
    reference = ad.read_h5ad(args.reference)
    query = ad.read_h5ad(args.query)
    from .workflow import enhance
    data = enhance(reference, query, cell_type_key=args.cell_type_key, spatial_key=args.spatial_key,
                   section_key=args.section_key, fold_key=args.fold_key, cells_per_spot_key=args.cells_per_spot_key,
                   per_cell=args.per_cell, projection_only=args.projection_only, genes=args.genes, fit_genes=args.fit_genes,
                   reference_layer=args.reference_layer, query_layer=args.query_layer, epochs=args.epochs,
                   n_hvgs=args.n_hvgs, max_cells_per_type=args.max_cells_per_type, backend=args.backend)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=args.output.parent) as temporary:
        staged = Path(temporary) / "result.h5ad"
        data.write_h5ad(staged, compression="gzip")
        if os.name == "nt":
            os.rename(staged, args.output)  # Windows fails if the destination exists.
        else:
            os.link(staged, args.output)
