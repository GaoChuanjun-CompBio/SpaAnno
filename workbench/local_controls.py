"""Pointwise local controls. Run python -B local_controls.py JOBDIR METHOD.

The estimators follow Table S2 and expression/{replay,local_controls}.py.
Use the GUI's SpaAnno panel and within-section spot folds. This is not a
replay of archived panels, masks, or block holdouts.
"""
from __future__ import annotations

import json
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import time

os.environ["HDF5_PLUGIN_PRELOAD"] = "::"
from engine import checksum, progress, save, validated

PARAMS = {
    "SpatialKNN": dict(label="Spatial kNN", k_max=5, metric="euclidean",
                       weighting="inverse distance", ties="stable input order"),
    "ExpressionKNN": dict(label="Expression kNN", k_max=15, metric="cosine",
                          weighting="positive cosine, uniform if sum <= 1e-12",
                          pca_max=30, pca_solver="randomized", seed=42),
    "TunedRidge": dict(label="Tuned Ridge", candidates=[1.,10.,100.,1000.,10000.], small_sample_alpha=100.,
                       inner_split="visible only; SHA256(alpha|id), every fifth row, MSE",seed=42),
    "LocalRidge": dict(label="Ridge", alpha=100.0, fit_intercept=True,
                       scaling="visible mean and population SD, SD < 1e-8 replaced with 1",
                       clip_min=0.0, seed=42),
}
UNITS = "estimated molecules per cell"


def predict(method, x, xy, visible, test, y_visible, train_ids=None):
    """x excludes every target column. y_visible contains only out-of-fold labels."""
    import numpy as np
    from scipy.spatial.distance import cdist
    from sklearn.decomposition import PCA
    from sklearn.linear_model import Ridge
    from sklearn.neighbors import NearestNeighbors

    if not len(visible) or np.intersect1d(visible, test).size:
        raise ValueError("同切片可见点不足或遮蔽分组错误。")
    p = PARAMS[method]
    if method != "SpatialKNN":
        a, b = x[visible], x[test]
        if method in ("LocalRidge","TunedRidge"):
            import hashlib
            alpha=p.get("alpha",100.)
            audit={}
            if method=="TunedRidge":
                if train_ids is None or len(train_ids)!=len(a):
                    raise ValueError("缺少可见点编号。")
                if len(a)>=10:
                    order=np.array(sorted(range(len(a)),key=lambda k:hashlib.sha256(("alpha|"+str(train_ids[k])).encode()).digest()))
                    hold=order[::5];tr=np.setdiff1d(order,hold)
                    mu,sd=a[tr].mean(0),a[tr].std(0)
                    sd[sd<1.e-8]=1.
                    losses=[]
                    for value in p["candidates"]:
                        inner=Ridge(alpha=value,fit_intercept=True,random_state=p["seed"])
                        inner.fit((a[tr]-mu)/sd,y_visible[tr])
                        held=np.maximum(0.,inner.predict((a[hold]-mu)/sd).reshape(len(hold),-1))
                        losses.append(float(np.mean((held-y_visible[hold])**2)))
                    alpha=p["candidates"][int(np.argmin(losses))]
                    audit.update(inner_mse=losses,inner_validation_n=len(hold))
                audit.update(alpha=alpha)
            mu, sd = a.mean(0), a.std(0)
            sd[sd < 1.e-8] = 1.
            model = Ridge(alpha=alpha, fit_intercept=True, random_state=p["seed"])
            model.fit((a-mu)/sd, y_visible)
            v = model.predict((b-mu)/sd).reshape(len(test), -1)
            return np.maximum(0., v), audit
        r = min(p["pca_max"], len(a)-1, a.shape[1])
        if r >= 2:
            model = PCA(n_components=r, svd_solver=p["pca_solver"], random_state=p["seed"])
            # A constant visible panel has no explained variance ratio. Only
            # the transformed rows are used, with uniform zero-similarity fallback.
            with np.errstate(invalid="ignore"):
                a = model.fit_transform(a)
            b = model.transform(b)

    k = min(p["k_max"], len(visible))
    info = dict(k=k)
    if method == "ExpressionKNN":
        info["pca_components"] = r if r >= 2 else 0
        knn = NearestNeighbors(n_neighbors=k, metric=p["metric"]).fit(a)
    else:
        train_xy = xy[visible]
    # Bound pairwise distance and neighbour-target allocations for large sections.
    batch = max(1, 2_000_000 // max(len(visible), k*y_visible.shape[1]))
    result = np.empty((len(test), y_visible.shape[1]))
    for start in range(0, len(test), batch):
        part = slice(start, start + batch)
        if method == "SpatialKNN":
            dd = cdist(xy[test[part]], train_xy, metric=p["metric"])
            near = np.argsort(dd, axis=1, kind="stable")[:, :k]
            inv = 1. / np.take_along_axis(dd, near, axis=1)
            weights = inv / inv.sum(axis=1, keepdims=True)
        else:
            distances, near = knn.kneighbors(b[part])
            sim = np.maximum(1.-distances, 0.)
            total = sim.sum(axis=1, keepdims=True)
            weights = np.divide(sim, total, out=np.full_like(sim, 1./k), where=total > 1.e-12)
        result[part] = np.einsum("ij,ijk->ik", weights, y_visible[near])
    return result, info


def panel(ref, query, genes):
    """Match the SpaAnno CLI's default feature axis. No reference rows enter a control fit."""
    import numpy as np
    from spaanno.enhancement.workflow import _col, _expression, _select_panel

    labels = _col(ref, "cell_type")
    rng = np.random.default_rng(42)
    selected = []
    for label in np.unique(labels):
        pool = np.flatnonzero(labels == label)
        selected.extend(pool if len(pool) <= 12 else rng.choice(pool, 12, replace=False))
    raw = _expression(ref, None, "reference", integer=True)[np.sort(selected)]
    fits = _select_panel(raw, ref.var_names, query.var_names, 256, genes)
    if fits.isin(genes).any() or not fits.isin(query.var_names).all():
        raise ValueError("拟合基因与目标基因未正确隔离。")
    return fits.tolist()


def compute(job, cfg, method):
    import anndata as ad
    import numpy as np
    import pandas as pd
    from spaanno.enhancement.workflow import _col, _default_folds, _dense, _expression

    genes, mode = cfg["genes"], cfg["mode"]
    query = ad.read_h5ad(job / "query.h5ad")
    counts = _expression(query, None, "query", integer=mode == "counts")
    cols = query.var_names.get_indexer(genes)
    absent = [g for g, i in zip(genes, cols) if i < 0]
    if absent:
        raise ValueError("局部对照要求全部目标基因在空间数据中实测。请先移除未测基因 " +
                         "、".join(absent[:6]) + "，再用同一组基因比较。")
    ref = ad.read_h5ad(job / "reference.h5ad")
    if not set(genes).issubset(ref.var_names):
        raise ValueError("参考中缺少目标基因，无法与 SpaAnno 对齐。")
    fits = [] if method == "SpatialKNN" else panel(ref, query, genes)
    del ref
    sections = _col(query, "section") if "section" in query.obs else np.full(len(query), "0")
    xy = np.asarray(query.obsm["spatial"], dtype=float)
    if xy.shape != (len(query), 2) or not np.isfinite(xy).all():
        raise ValueError("每个点需要两个有限的平面坐标。")
    if not pd.MultiIndex.from_arrays([sections, *xy.T]).is_unique:
        raise ValueError("同切片内的点位坐标不可重复。")
    occ = np.ones(len(query))
    if mode == "counts":
        occ = query.obs["n_cells"].to_numpy(dtype=float)
        if not (np.isfinite(occ).all() and (occ >= 1).all() and (np.floor(occ) == occ).all()):
            raise ValueError("原始计数模式要求每个点提供正整数细胞数 n_cells。")
    raw = _dense(counts[:, cols], float) / occ[:, None]
    values = np.full_like(raw, np.nan)
    folds = np.empty(len(query), dtype=object)
    audit = []
    fit_counts = counts[:, query.var_names.get_indexer(fits)] if fits else None
    for section in np.unique(sections):
        rows = np.flatnonzero(sections == section)
        if len(rows) < 2:
            raise ValueError("局部对照要求每张切片至少两个点。")
        plan = _default_folds(query.obs_names[rows])
        folds[rows] = plan
        x = None if not fits else np.log1p(_dense(fit_counts[rows], float) / occ[rows, None])
        record = dict(section=str(section), points=len(rows), recovery=[])
        audit.append(record)
        for fold in np.unique(plan):
            train, test = np.flatnonzero(plan != fold), np.flatnonzero(plan == fold)
            prediction, info = predict(method, x, xy[rows], train, test, raw[rows[train]],query.obs_names[rows[train]])
            values[rows[test]] = prediction
            record["recovery"].append(dict(fold=str(fold), visible=len(train),
                                           predicted=len(test), **info))
    if not np.isfinite(values).all() or (values < 0).any() or not np.isfinite(raw).all():
        raise ArithmeticError("局部恢复输出含缺失或无效数值。")
    detail = dict(source=[method]*len(genes), measured=[True]*len(genes),
                  fit_genes=len(fits), reconstruction_fold=folds.tolist(), method=method)
    result = dict(task="enhance", method=method, mode=mode, ids=query.obs_names.astype(str).tolist(),
                  sections=sections.tolist(), xy=xy.tolist(), names=genes, raw=raw.tolist(),
                  values=values.tolist(), projection=None, units=UNITS, detail=detail, device="cpu")
    meta = dict(method=method, parameters=PARAMS[method], mode=mode, units=UNITS, spots=len(query),
                genes=genes, source=detail["source"], measured=detail["measured"],
                fit_genes=fits, sections=audit, execution=dict(selected="cpu", threads=1),
                mask="SpaAnno within-section point folds by spot ID (up to 5)",
                features="coordinates only" if not fits else "log1p(molecules per cell) on GUI SpaAnno panel",
                reference="none in estimator; shared panel selection only" if fits else "none",
                scope="Table S2 estimators on GUI inputs. No archived masks, or block holdouts.")
    return result, meta


def run(job, method):
    if (job / "result.json").exists():
        raise FileExistsError("本次任务已有完整结果，请新建对照任务。")
    cfg = validated(job)
    if method not in PARAMS:
        raise ValueError("请检查局部恢复方法的名称。")
    if cfg["task"] != "enhance" or cfg["mode"] not in ("counts", "percell"):
        raise ValueError("局部对照仅支持实测计数或每细胞表达恢复，不能用于整基因投影或注释。")
    progress(f"正在运行 {PARAMS[method]['label']}，同一切片内按点位分折")
    import pandas as pd
    from threadpoolctl import threadpool_limits
    from spaanno.enhancement import workflow

    with threadpool_limits(1):
        result, meta = compute(job, cfg, method)
    meta["inputs_sha256"] = {name: checksum(job / name) for name in
                            ("config.json", "reference.h5ad", "query.h5ad")}
    meta["source_sha256"] = {p.name: checksum(p) for p in (Path(__file__), Path(workflow.__file__))}
    with TemporaryDirectory(prefix=".control-", dir=job) as tmp:
        stage = Path(tmp)
        for key, file in (("values", "enhanced.csv"), ("raw", "observed.csv")):
            pd.DataFrame(result[key], index=result["ids"], columns=result["names"]).to_csv(
                stage / file, index_label="spot")
        pd.DataFrame({"section": result["sections"], "reconstruction_fold":
                      result["detail"]["reconstruction_fold"]}, index=result["ids"]).to_csv(
                          stage / "diagnostics.csv", index_label="spot")
        save(stage / "run.json", meta)
        save(stage / "result.json", result)
        for name in ("enhanced.csv", "observed.csv", "diagnostics.csv", "run.json", "result.json"):
            (stage / name).replace(job / name)


if __name__ == "__main__":
    # Set these before loading the numerical libraries in this isolated worker.
    for key in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "BLIS_NUM_THREADS"):
        os.environ[key] = "1"
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8", errors="replace")
    if len(sys.argv) != 3 or not Path(sys.argv[1]).is_dir():
        sys.exit("用法 python -B local_controls.py JOBDIR METHOD")
    jobdir = Path(sys.argv[1]).resolve()
    started = time.perf_counter()
    try:
        run(jobdir, sys.argv[2])
    except Exception as exc:
        message = ("可用内存不足，请减少同时运行的任务。" if isinstance(exc, MemoryError)
                   else f"计算未完成。{str(exc).strip() or type(exc).__name__}")
        if not (jobdir / "result.json").exists():
            with TemporaryDirectory(dir=jobdir) as tmp:
                note = Path(tmp) / "error.txt"
                note.write_text(message, encoding="utf-8")
                note.replace(jobdir / "error.txt")
        progress(message)
        sys.exit(1)
    progress(f"计算完成，实际设备 cpu，用时 {time.perf_counter()-started:.1f} 秒")
