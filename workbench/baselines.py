"""CPU composition comparators for standardised, preflighted reference-mode jobs.

Only the two labelled-reference files shipped with this application are imported.
No spatial-donor training, query labels, masks or evaluation results are consumed.
"""

from __future__ import annotations

import hashlib
import importlib.util
from importlib import metadata
import json
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import time

APP = Path(__file__).resolve().parent
SRC = APP / "src" / "spaanno"
METHODS = ("NNLS", "Ridge", "KNN15")
SEED = 42
N_TRAIN = 2048
CAP = 128
ALPHA = 100
K = 15
REQUIRED = ("config.json", "report.json", "reference.h5ad", "query.h5ad")


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def write(path, content):
    with path.open("w", encoding="utf-8") as f:
        json.dump(content, f, ensure_ascii=False, allow_nan=False, separators=(",", ":"))


def from_source(name, file):
    spec = importlib.util.spec_from_file_location(name, file)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def read_job(job, method):
    if method not in METHODS:
        raise ValueError("请选择 NNLS、Ridge 或 KNN15，不会自动更换方法。")
    if (job / "result.json").exists():
        raise FileExistsError("任务已有结果，请为每种方法新建结果目录。")
    if any(not (job / name).is_file() for name in REQUIRED):
        raise ValueError("缺少预检生成的文件，请先完成细胞组成输入检查。")
    cfg = json.loads((job / "config.json").read_text(encoding="utf-8-sig"))
    report = json.loads((job / "report.json").read_text(encoding="utf-8-sig"))
    if cfg.get("task") != "annotate" or cfg.get("mode") != "reference":
        raise ValueError("三项对照只用于参考细胞组成注释，不能用于切片迁移或基因恢复。")
    if cfg.get("seed", SEED) != SEED:
        raise ValueError("当前参考混合对照固定使用随机种子 42。")
    if method == "NNLS" and cfg.get("nnls_protocol", "imaging") not in ("imaging", "barcode"):
        raise ValueError("NNLS 需要选择成像原始均值或条码归一化口径。")
    return cfg, report


def panel(job, report):
    import anndata as ad
    import h5py
    import numpy as np

    inputs = from_source("spaanno_gui_counts", SRC / "annotation" / "inputs.py")

    def read(name, labels=None):
        file = job / (name + ".h5ad")
        with h5py.File(file, "r") as h:
            key = "counts" if "layers/counts" in h else "X"
        return inputs.read_counts(file, key, labels), key

    ref, r_layer = read("reference", "cell_type")
    query, q_layer = read("query")
    # Same supported types and active gene set as reference-mode SpaAnno. Do not
    # cap at 1000 here: the published controls have their own sampling policies.
    r, q, genes, rows, population = inputs.align(ref, query, False, minimum=8, limit=len(ref.rows))
    if report.get("spots") != len(query.rows) or report.get("cells") != len(ref.rows) or report.get("shared") != len(genes):
        raise ValueError("预检报告与输入维度不一致，请对这批数据重新预检。")
    # The archived controls expect inputs in a common, pre-aligned order.
    # Retain the input reference order, including when only the query is shuffled.
    upper = ref.genes.str.upper()
    order = upper[upper.isin(genes)]
    idx = genes.get_indexer(order)
    if len(idx) != len(genes) or np.min(idx) < 0 or not order.is_unique:
        raise ValueError("参考与查询的共有基因顺序无法唯一对应。")
    r = r[rows][:, idx].tocsr()
    q = q[:, idx].tocsr()
    labels = ref.labels[rows]
    with h5py.File(job / "query.h5ad", "r") as f:
        xy = np.asarray(ad.io.read_elem(f["obsm/spatial"]), dtype=float) if "obsm/spatial" in f else None
        sections = (inputs._strings(f["obs"], "section").tolist()
                    if "section" in f["obs"] else ["0"] * len(query.rows))
    if xy is not None and (xy.shape != (len(query.rows), 2) or not np.isfinite(xy).all()):
        raise ValueError("点位坐标不完整，无法按原顺序导出。")
    prep = dict(reference_layer=r_layer, query_layer=q_layer, label_key="cell_type",
                input="untransformed nonnegative integer counts",
                alignment="SpaAnno reference-mode active shared genes, unique uppercase IDs, reference order",
                exclude_controls=["blank", "negcontrol", "negativecontrol", "empty", "unused"],
                reserved_labels=["__other__", "__unassigned__"], minimum_positive_cells_per_type=8,
                eligible_reference_cells=len(rows), eligible_cells_by_type=population,
                excluded_reference_cells=len(ref.rows)-len(rows), shared_genes=len(order),
                genes=order.tolist(), uses_query_labels=False, uses_coordinates_for_fit=False,
                uses_donor_grids=False)
    return r, labels, order, q, query.rows.tolist(), xy, sections, prep


def nnls_prediction(ref, labels, query, classes, protocol):
    import numpy as np
    from scipy.optimize import nnls

    # Raw imaging signatures retain library yield. Barcode signatures are
    # separately normalised before NNLS; these are different estimators.
    basis = np.column_stack([np.asarray(ref[labels == k].mean(axis=0)).ravel() for k in classes])
    barcode = protocol == "barcode"
    if np.any(basis.sum(0) <= 0):
        raise ValueError("参考中有类别的平均表达为零，无法拟合 NNLS。")
    if barcode:
        basis = basis.astype(np.float64)
        basis /= basis.sum(0)
    limit = 1000 if barcode else 10 * len(classes)
    pred = np.empty((query.shape[0], len(classes)), dtype=float)
    for i in range(query.shape[0]):
        x = query[i].toarray().ravel().astype(float)
        if barcode:
            x /= x.sum()
        pred[i] = nnls(basis, x, maxiter=limit)[0]
    sums = pred.sum(axis=1, keepdims=True)
    if not np.isfinite(pred).all() or (sums <= 0).any():
        raise ArithmeticError("NNLS 存在无有效系数的点位，未填补或删除这些点。")
    params = dict(protocol=protocol, solver="scipy.optimize.nnls", maxiter=limit,
                  reference_signature="mean raw counts by type",
                  normalize_signatures_before_fit=barcode, normalize_query_before_fit=barcode,
                  postprocessing="normalize fitted coefficients to unit sum per spot",
                  selected_reference_cells=ref.shape[0], seed=None, deterministic=True)
    return pred / sums, params


def root_fractions(counts):
    import numpy as np

    x = np.asarray(counts, dtype=float)
    if not np.isfinite(x).all() or np.min(x) < 0 or (x.sum(1) <= 0).any():
        raise ValueError("混合训练点或空间点的总计数为零或无效。")
    return np.sqrt(x / x.sum(axis=1, keepdims=True))


def simplex(values):
    import numpy as np

    ordered = np.sort(values, axis=1)[:, ::-1]
    excess = np.cumsum(ordered, axis=1) - 1
    rho = np.sum(ordered - excess / np.arange(1, values.shape[1] + 1) > 0, axis=1) - 1
    theta = excess[np.arange(len(values)), rho] / (rho + 1)
    return np.maximum(values - theta[:, None], 0)


def mixture_prediction(method, ref, labels, genes, query, classes):
    import anndata as ad
    import numpy as np
    import pandas as pd
    from sklearn.linear_model import Ridge
    from sklearn.neighbors import KNeighborsRegressor
    from sklearn.preprocessing import StandardScaler

    generator = from_source("spaanno_gui_mixtures", SRC / "pseudo_spot_v2_matched.py")
    rng = np.random.default_rng(SEED)
    parts = []
    for name in classes:
        pool = np.flatnonzero(labels == name)
        if len(pool) > CAP:
            pool = np.sort(rng.choice(pool, size=CAP, replace=False))
        parts.append(pool)
    keep = np.concatenate(parts)
    sample = ad.AnnData(X=ref[keep], obs=pd.DataFrame({"cell_type": labels[keep]}, index=keep.astype(str)),
                        var=pd.DataFrame(index=genes))
    print(f"{method} 正在从参考细胞生成 {N_TRAIN} 个混合点", flush=True)
    mixed = generator.generate_pseudo_spots_v2_matched(sample, n_pseudo=N_TRAIN, min_cells_per_type=1, seed=SEED)
    if mixed.cell_type_names != classes:
        raise ValueError("模拟混合时细胞类型发生变化，已停止该对照。")
    compositions = np.expm1(mixed.X.astype(float))
    valid = compositions.sum(1) > 0
    train = root_fractions(compositions[valid])
    y = mixed.proportions[valid].astype(float)
    params = dict(protocol="reference_mixtures_v1", seed=SEED, n_pseudo=N_TRAIN,
                  generator_parameters=mixed.params, usable_mixtures=int(valid.sum()),
                  max_reference_per_type=CAP, selected_reference_cells=len(keep),
                  selected_reference_index_sha256=hashlib.sha256(np.asarray(keep, dtype="<i8").tobytes()).hexdigest(),
                  mixture_proportions_sha256=hashlib.sha256(np.ascontiguousarray(y, dtype="<f8").tobytes()).hexdigest(),
                  features="square root of per-row gene fractions, expm1 on log1p CP10K mixtures first")
    del sample, mixed, compositions
    if len(y) < K or (y.sum(0) <= 0).any():
        raise ValueError("非空训练混合点不足 15 个，或有参考类型未得到训练支持。")
    print(f"{method} 正在拟合并预测各点的细胞组成", flush=True)
    if method == "Ridge":
        scaler = StandardScaler().fit(train)
        model = Ridge(alpha=ALPHA).fit(scaler.transform(train), y)
        params.update(ridge_alpha=ALPHA, solver="auto", scaling="StandardScaler fit on mixtures only",
                      fit_intercept=True, postprocessing="Euclidean projection onto probability simplex")
    else:
        model = KNeighborsRegressor(n_neighbors=K, weights="uniform", metric="cosine", n_jobs=1).fit(train, y)
        params.update(knn_neighbors=K, knn_metric="cosine", knn_weights="uniform", n_jobs=1)
    # Bound dense query memory without changing the reference fit.
    batch = min(query.shape[0], max(1, 2_000_000 // query.shape[1]))
    params["query_batch_size"] = batch
    pred = np.empty((query.shape[0], len(classes)))
    for start in range(0, len(pred), batch):
        x = root_fractions(query[start:start+batch].toarray())
        pred[start:start+batch] = (simplex(model.predict(scaler.transform(x)))
                                   if method == "Ridge" else model.predict(x))
    return pred, params


def receipts(job, stage, method, config, run):
    inputs = {file: digest(job / file) for file in REQUIRED}
    source = [Path(__file__).resolve(), SRC / "annotation" / "inputs.py"]
    if method != "NNLS":
        source.append(SRC / "pseudo_spot_v2_matched.py")
    files = {file.relative_to(APP).as_posix(): digest(file) for file in source}
    write(stage / "provenance.json", dict(method=method, requested=config, selected_device="cpu",
          inputs_sha256=inputs, source_sha256=files, resolved_parameters=run["parameters"],
          packages=run["packages"], python=run["python"], argv=["python", "-B", "baselines.py", "JOBDIR", method]))
    (stage / "rerun.txt").write_text(
        "请将 config.json、report.json、reference.h5ad、query.h5ad 复制到新的空目录 JOBDIR。\n"
        "使用与 provenance.json 中相同的程序和 Python 环境，在 SpaAnno 目录执行以下命令，"
        "将 JOBDIR 换成该目录的完整路径。\n"
        f'python -B baselines.py "JOBDIR" {method}\n', encoding="utf-8")


def run(job, method):
    cfg, report = read_job(job, method)
    started = time.perf_counter()
    print(f"正在检查 {method} 的参考与空间计数，使用单线程 CPU", flush=True)
    import numpy as np
    import pandas as pd
    from threadpoolctl import threadpool_limits

    ref, labels, genes, query, ids, xy, sections, prep = panel(job, report)
    classes = sorted(set(labels.tolist()))
    with threadpool_limits(limits=1):
        if method == "NNLS":
            values, params = nnls_prediction(ref, labels, query, classes, cfg.get("nnls_protocol", "imaging"))
        else:
            values, params = mixture_prediction(method, ref, labels, genes, query, classes)
    if (values.shape != (len(ids), len(classes)) or not np.isfinite(values).all() or
            np.min(values) < 0 or not np.allclose(values.sum(1), 1, rtol=0, atol=1e-6)):
        raise ArithmeticError(f"{method} 未通过比例、形状或完整性检查，不输出替代解。")
    table = pd.DataFrame(values, index=ids, columns=classes)
    dominant = pd.DataFrame({"dominant_type": table.idxmax(axis=1), "dominant_fraction": table.max(axis=1)})
    versions = {p: metadata.version(p) for p in ("anndata", "h5py", "numpy", "pandas", "scipy",
                                               "scikit-learn", "threadpoolctl")}
    run_data = dict(method=method, route="reference-comparator", spots=len(ids), classes=classes,
                    shared_genes=len(genes), preprocessing=prep, parameters=params,
                    seed=params["seed"], packages=versions, python=sys.version.split()[0],
                    implementation="SpaAnno GUI reference comparators 1",
                    execution=dict(selected="cpu", threads=1, requested="cpu",
                                   elapsed_s=round(time.perf_counter() - started, 6)))
    detail = dict(method=method, protocol=params["protocol"], shared_genes=len(genes),
                  selected_reference_cells=params["selected_reference_cells"])
    result = dict(task="annotate", method=method, mode="reference", device="cpu", ids=ids, sections=sections,
                  xy=None if xy is None else xy.tolist(), names=classes, values=values.tolist(), raw=None,
                  projection=None, units="fraction", detail=detail)
    with TemporaryDirectory(prefix=".comparator-", dir=job) as folder:
        stage = Path(folder)
        table.to_csv(stage / "fractions.csv", index_label="spot")
        dominant.to_csv(stage / "annotations.csv", index_label="spot")
        write(stage / "run.json", run_data)
        receipts(job, stage, method, cfg, run_data)
        write(stage / "result.json", result)
        for file in stage.iterdir():
            if file.name != "result.json":
                file.replace(job / file.name)
        (stage / "result.json").replace(job / "result.json")
    print(f"{method} 已完成，共 {len(ids)} 个点位、{len(classes)} 种细胞类型", flush=True)


if __name__ == "__main__":
    for stream in (sys.stdout, sys.stderr):
        if stream is not None and hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8", errors="replace")
    if len(sys.argv) != 3 or not Path(sys.argv[1]).is_dir():
        sys.exit("用法 python -B baselines.py JOBDIR NNLS|Ridge|KNN15")
    for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "BLIS_NUM_THREADS",
                "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
        os.environ[key] = "1"
    target = Path(sys.argv[1]).resolve()
    try:
        run(target, sys.argv[2])
    except Exception as exc:
        if isinstance(exc, MemoryError):
            msg = "内存不足，未更换算法或减少参考面板。请释放内存后再试。"
        elif isinstance(exc, ImportError):
            msg = f"对照依赖不可用，请核对随附的 Python 环境。{exc}"
        else:
            msg = f"{sys.argv[2]} 计算未完成。{str(exc).strip() or type(exc).__name__}"
        if not (target / "result.json").exists():
            with TemporaryDirectory(dir=target) as folder:
                file = Path(folder) / "error.txt"
                file.write_text(msg, encoding="utf-8")
                file.replace(target / "error.txt")
        print(msg, flush=True)
        sys.exit(1)
