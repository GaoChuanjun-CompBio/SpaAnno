"""One isolated local job. Run with python -B engine.py JOBDIR."""

from __future__ import annotations

import csv
import hashlib
from importlib import metadata
import json
import math
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import time

APP = Path(__file__).resolve().parent
sys.path.insert(0, str(APP / "src"))


def progress(text):
    print(text, flush=True)


def save(path, data):
    with path.open("w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, allow_nan=False, separators=(",", ":"))


def checksum(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def validated(job):
    cfg = json.loads((job / "config.json").read_text(encoding="utf-8-sig"))
    task = cfg.get("task")
    mode = cfg.get("mode")
    modes = {"annotate": ("reference", "transfer"), "enhance": ("counts", "percell", "projection")}
    if task not in modes or mode not in modes[task]:
        raise ValueError("请先选择计算任务和对应的输入模式。")
    if cfg.get("device", "auto") not in ("cpu", "cuda", "directml", "auto"):
        raise ValueError("设备选项无效，请改用自动选择、CPU、CUDA 或 DirectML。")
    if cfg.get("seed", 42) != 42:
        raise ValueError("当前算法使用内置随机种子，不支持更改。请使用默认设置 42。")
    if mode == "reference" and cfg.get("calibration", "auto") not in ("auto", "frequency", "expression"):
        raise ValueError("参考校准方式无效。")
    if mode == "transfer":
        width = cfg.get("grid_width")
        if type(width) not in (int, float) or not math.isfinite(width) or width <= 0:
            raise ValueError("请填写正数网格边长，使用与训练切片坐标一致的长度单位。")
    if task == "enhance":
        genes = cfg.get("genes")
        if not isinstance(genes, list) or not genes or any(
            not isinstance(g, str) or not g.strip() or g.startswith("-") or "\0" in g for g in genes
        ) or len(genes) != len(set(genes)):
            raise ValueError("请提供不重复的目标基因名。基因名不能为空或以连字符开头。")
    for f in ("reference.h5ad", "query.h5ad"):
        if not (job / f).is_file():
            raise ValueError(f"缺少 {f}，请重新完成输入检查。")
    return cfg


def arguments(cfg):
    import h5py
    import anndata as ad
    import numpy as np

    def layer(h5):
        return "counts" if "layers/counts" in h5 else "X"

    with h5py.File("reference.h5ad", "r") as ref, h5py.File("query.h5ad", "r") as q:
        obs = ad.io.read_elem(q["obs"])
        xy = None
        if "obsm/spatial" in q:
            xy = np.asarray(ad.io.read_elem(q["obsm/spatial"]), dtype=float)
            if xy.shape != (len(obs), 2) or not np.isfinite(xy).all():
                raise ValueError("请为每个点提供一对有效的二维坐标。")
        argv = [cfg["task"], "--reference", "reference.h5ad", "--query", "query.h5ad",
                "--reference-layer", layer(ref), "--query-layer", layer(q),
                "--backend", cfg.get("device", "auto")]
    if cfg["task"] == "annotate":
        if cfg["mode"] == "transfer":
            argv.extend(["--spatial-donors", "--grid-width", str(cfg["grid_width"])])
        else:
            argv.extend(["--reference-calibration", cfg.get("calibration", "auto")])
        argv.extend(["--output", "annotation"])
    else:
        argv.extend({"counts": ["--cells-per-spot-key", "n_cells"], "percell": ["--per-cell"],
                     "projection": ["--projection-only"]}[cfg["mode"]])
        if "section" in obs:
            argv.extend(["--section-key", "section"])
        argv.extend(["--genes", *cfg["genes"], "--output", "enhanced.h5ad"])
    return argv, obs, xy


def annotation(stage, ids):
    import numpy as np

    folder = stage / "annotation"
    run = json.loads((folder / "run.json").read_text(encoding="utf-8"))
    with (folder / "fractions.csv").open(encoding="utf-8", newline="") as fh:
        rows = csv.reader(fh)
        names = next(rows)[1:]
        if names != run["classes"]:
            raise ArithmeticError("注释结果的类别顺序与运行记录不一致。")
        values = np.empty((len(ids), len(names)))
        for i, (spot, row) in enumerate(zip(ids, rows, strict=True)):
            if row[0] != spot:
                raise ArithmeticError("注释结果点位顺序异常。")
            values[i] = row[1:]
    if not np.isfinite(values).all() or values.min() < 0 or not np.allclose(
        values.sum(1), 1, atol=1e-6, rtol=0
    ):
        raise ArithmeticError("输出比例未通过非负性和逐点总和检查。")
    for file in folder.iterdir():
        file.rename(stage / file.name)
    detail = {k: run[k] for k in ("route", "shared_genes", "selected_reference_cells",
              "reference_fit", "reference_calibration", "reference_matching", "geometry") if k in run}
    return dict(names=names, values=values.tolist(), raw=None, projection=None, units="fraction",
                detail=detail, device=run["execution"]["selected"])


def observations(args, names, obs):
    """Read only requested features. Absence of a gene is distinct from measured zero."""
    import anndata as ad
    import h5py
    import numpy as np
    import pandas as pd
    from scipy import sparse

    with h5py.File(args.query, "r") as q:
        genes = ad.io.read_elem(q["var"]).index
        idx = genes.get_indexer(names)
        measured = idx >= 0
        if not measured.any() or args.projection_only:
            return measured, None
        node = q["X" if args.query_layer == "X" else "layers/" + args.query_layer]
        data = node if isinstance(node, h5py.Dataset) else ad.io.sparse_dataset(node)
        cols = np.flatnonzero(measured)
        cols = cols[np.argsort(idx[cols])]
        part = data[:, idx[cols]]
        raw = np.asarray(part.toarray() if sparse.issparse(part) else part, dtype=float)
    if args.cells_per_spot_key:
        raw /= obs[args.cells_per_spot_key].to_numpy(dtype=float)[:, None]
    if not np.isfinite(raw).all():
        raise ValueError("点位实测表达量含无效数值。")
    frame = pd.DataFrame(raw, index=obs.index, columns=[names[i] for i in cols])
    return measured, frame.reindex(columns=names)


def enhancement(stage, args, obs, xy):
    import anndata as ad
    import h5py
    import numpy as np
    import pandas as pd

    # Keep the potentially large spot-to-reference mapping on disk.
    with h5py.File(stage / "enhanced.h5ad", "r") as h:
        var = ad.io.read_elem(h["var"])
        diagnostics = ad.io.read_elem(h["obs"])
        uns = ad.io.read_elem(h["uns"])
        coords = ad.io.read_elem(h["obsm/spatial"])
        values = ad.io.read_elem(h["X"])
        projection = ad.io.read_elem(h["layers/reference_baseline"])
    if not diagnostics.index.equals(obs.index) or not np.array_equal(coords, xy):
        raise ArithmeticError("恢复结果的点位顺序或坐标与输入不一致。")
    names = var.index.tolist()
    fit = list(map(str, uns["fit_genes"]))
    if names != args.genes or var["used_for_mapping"].any() or set(names).intersection(fit):
        raise ArithmeticError("输出基因清单或拟合基因隔离检查未通过。")
    if not all(np.isfinite(x).all() and x.min() >= 0 for x in (values, projection)):
        raise ArithmeticError("表达恢复输出含无效数值。")
    measured, raw = observations(args, names, obs)
    sources = var["source"].tolist()
    proj_cols = np.asarray(sources) == "reference_projection"
    if not np.array_equal(values[:, proj_cols], projection[:, proj_cols]):
        raise ArithmeticError("纯投影结果与参考基线不一致。")
    for name, data in (("enhanced", values), ("projection", projection)):
        pd.DataFrame(data, index=obs.index, columns=names).to_csv(stage / f"{name}.csv", index_label="spot")
    if raw is not None:
        raw.to_csv(stage / "observed.csv", index_label="spot")
    diagnostics.to_csv(stage / "diagnostics.csv", index_label="spot")
    report = json.loads(uns["execution_json"])
    detail = dict(source=sources, measured=measured.tolist(), fit_genes=len(fit))
    for field in ("n_residual_neighbors", "dual_fraction", "spatial_graph_weight",
                  "regional_fraction", "reconstruction_fold"):
        if field in diagnostics:
            series = diagnostics[field].astype(object)
            detail[field] = series.where(series.notna(), None).tolist()
    units = str(uns["units"])
    save(stage / "run.json", dict(execution=report, units=units, spots=len(obs), genes=names,
        measured=measured.tolist(), source=sources, fit_genes=fit, mapping_backend=str(uns["mapping_backend"]),
        sections=json.loads(uns["sections_json"])))
    return dict(names=names, values=values.tolist(), projection=projection.tolist(), units=units,
                raw=None if raw is None else raw.astype(object).where(raw.notna(), None).values.tolist(),
                detail=detail, device=report["selected"])


def provenance(stage, cfg, argv, params, selected):
    from spaanno import __version__

    packages = {}
    for package in ("anndata", "h5py", "numpy", "pandas", "scanpy", "scipy", "scikit-learn",
                    "torch", "onnxruntime", "onnxruntime-directml", "threadpoolctl"):
        try:
            packages[package] = metadata.version(package)
        except metadata.PackageNotFoundError:
            pass
    inputs = {f: checksum(Path(f)) for f in ("config.json", "query.h5ad", "reference.h5ad")}
    source = APP / "src" / "spaanno"
    code = {p.relative_to(source).as_posix(): checksum(p) for p in sorted(source.rglob("*.py"))}
    save(stage / "provenance.json", dict(spaanno=__version__, python=sys.version.split()[0],
        packages=packages, requested=cfg, resolved_parameters=params, selected_device=selected,
        randomization="Frozen algorithm defaults", argv=["python", "-B", "-m", "spaanno", *argv],
        inputs_sha256=inputs, source_sha256=code, engine_sha256=checksum(Path(__file__))))
    # This script never interpolates imported data or user parameters as code.
    (stage / "rerun.txt").write_text(RERUN, encoding="utf-8")


RERUN = '''# 解压结果后，在配套的 SpaAnno 软件目录和 Python 环境中运行
# python -B "/path/to/results/rerun.txt"
# Use the matching SpaAnno folder as the working directory. Run with the original environment.
# Inputs stay untouched. A new replay-* folder will be created next to this file.
from pathlib import Path
import hashlib, json, shutil, subprocess, sys, tempfile
base = Path(__file__).resolve().parent
engine = Path.cwd() / "engine.py"
receipt = json.loads((base / "provenance.json").read_text(encoding="utf-8"))
def digest(p):
    with p.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()
if not engine.is_file() or digest(engine) != receipt["engine_sha256"]:
    sys.exit("Use the original SpaAnno software directory and matching engine.py.")
src = engine.parent / "src" / "spaanno"
if {p.relative_to(src).as_posix(): digest(p) for p in src.rglob("*.py")} != receipt["source_sha256"]:
    sys.exit("SpaAnno source files differ from the original run.")
files = ("config.json", "reference.h5ad", "query.h5ad")
for name in files:
    if digest(base / name) != receipt["inputs_sha256"][name]:
        sys.exit("File changed: " + name)
dest = Path(tempfile.mkdtemp(prefix="replay-", dir=base))
for name in files:
    shutil.copyfile(base / name, dest / name)
print(dest, flush=True)
subprocess.run([sys.executable, "-B", str(engine), str(dest)], check=True)
'''


def run(job):
    started = time.perf_counter()
    if (job / "result.json").exists():
        raise FileExistsError("本次任务已有完整结果，请创建新任务，避免覆盖。")
    cfg = validated(job)
    progress("正在加载 SpaAnno 并检查输入")
    import spaanno
    from spaanno import devices
    from spaanno.cli import parser

    if not Path(spaanno.__file__).resolve().is_relative_to((APP / "src").resolve()):
        raise ImportError("未找到配套的 SpaAnno 版本，请检查程序目录中的 src。")
    os.chdir(job)
    argv, obs, xy = arguments(cfg)
    args = parser().parse_args(argv)
    params = {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items() if k != "paper_run"}
    ids = obs.index.astype(str).tolist()
    sections = obs["section"].astype(str).tolist() if "section" in obs else ["0"] * len(obs)
    with TemporaryDirectory(prefix=".results-", dir=job) as tmp:
        stage = Path(tmp)
        args.output = stage.relative_to(job) / args.output
        name = "细胞类型注释" if cfg["task"] == "annotate" else "基因表达恢复"
        progress(f"正在运行{name}，共 {len(ids)} 个点位")
        with devices.cli_events():
            args.paper_run(args)
        progress("正在核对点位顺序和计算结果")
        output = annotation(stage, ids) if cfg["task"] == "annotate" else enhancement(stage, args, obs, xy)
        progress("正在保存结果和复现记录")
        provenance(stage, cfg, argv, params, output["device"])
        result = dict(task=cfg["task"], mode=cfg["mode"], ids=ids, sections=sections,
                      xy=None if xy is None else xy.tolist(), **output)
        save(stage / "result.json", result)
        for f in stage.iterdir():
            if f.is_file() and f.name != "result.json":
                f.replace(job / f.name)
        (stage / "result.json").replace(job / "result.json")
    progress(f"计算完成，实际设备 {output['device']}，用时 {time.perf_counter()-started:.1f} 秒")


if __name__ == "__main__":
    for stream in (sys.stdout, sys.stderr):
        if stream is not None and hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8", errors="replace")
    if len(sys.argv) != 2 or not Path(sys.argv[1]).is_dir():
        sys.exit("用法 python -B engine.py JOBDIR")
    target = Path(sys.argv[1]).resolve()
    try:
        run(target)
    except (Exception, SystemExit) as exc:
        if isinstance(exc, MemoryError):
            message = "可用内存不足，请关闭其他占用内存的程序或分批处理较小的目标基因集。"
        elif isinstance(exc, ImportError):
            message = f"计算环境缺少配套依赖，请检查安装。{exc}"
        elif isinstance(exc, OSError) and exc.errno == 28:
            message = "磁盘空间不足，请留出足够空间后再试。"
        elif type(exc).__name__ == "DeviceError":
            message = f"当前设备不可用，请选择自动模式或 CPU。{exc}"
        elif str(exc).startswith("Output genes must be"):
            message = "目标基因必须在参考中存在且名称唯一，请检查大小写和基因编号。"
        elif str(exc).startswith("No fitting genes left"):
            message = "移除目标基因后没有可用于拟合的共有基因，请减少目标基因或核对基因名。"
        else:
            message = f"计算未完成。{str(exc).strip() or type(exc).__name__}"
        if not (target / "result.json").exists():
            with TemporaryDirectory(dir=target) as tmp:
                note = Path(tmp) / "error.txt"
                note.write_text(message, encoding="utf-8")
                note.replace(target / "error.txt")
        progress(message)
        sys.exit(1)
