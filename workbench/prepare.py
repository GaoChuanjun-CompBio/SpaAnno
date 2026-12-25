"""Local SpaAnno import worker: validate without fitting and write a minimal AnnData pair."""
from __future__ import annotations

import csv
import importlib.util
import json
import os
from pathlib import Path
import stat
import sys
from tempfile import TemporaryDirectory

# Use only HDF5's built-in codecs. No downloaded plugins or external HDF5 storage.
os.environ["HDF5_PLUGIN_PRELOAD"] = "::"

import anndata as ad
import h5py
import numpy as np
import pandas as pd
from scipy import sparse


if __name__=="__main__":
    sys.modules["prepare"]=sys.modules[__name__]

class InputError(ValueError):
    """An actionable message safe to show in the local UI."""


def require(condition, message):
    if not condition:
        raise InputError(message)


def is_link(path):
    info = path.lstat()
    return stat.S_ISLNK(info.st_mode) or bool(
        getattr(info, "st_file_attributes", 0) & stat.FILE_ATTRIBUTE_REPARSE_POINT)


def find_one(job, names, required=False):
    files = []
    for name in names:
        file = job / name
        if os.path.lexists(file):
            require(not is_link(file) and file.is_file(), f"{name} 必须是普通文件，不能是链接。")
            files.append(file)
    require(len(files) < 2, f"同一输入存在多个文件，请只保留一种格式（{'、'.join(names)}）。")
    require(files or not required, f"请提供 {' 或 '.join(names)}。")
    return files[0] if files else None


def text(value):
    return value.decode("utf-8") if isinstance(value, bytes) else str(value)


def identifiers(values, item, unique=True):
    raw = np.asarray(values)
    require(raw.ndim == 1 and len(raw) and not pd.isna(raw).any(), f"{item}不能为空或缺失。")
    result = pd.Index([text(v) for v in raw])
    for i, v in enumerate(result):
        if not v or v.strip() != v or not v.isprintable():
            raise InputError(f"{item}第 {i+1} 项为空，或含首尾空格、控制字符。请检查原文件。")
    if unique and not result.is_unique:
        example = result[result.duplicated()][0]
        raise InputError(f"{item}有重复值“{example[:60]}”。请先明确唯一标识，程序不会自动合并。")
    return result


def check_values(values, item, integer):
    require(values.dtype.kind in "iuf" and np.isfinite(values).all() and
            (values >= 0).all(), f"{item}只能含有限的非负数，空值不能用 0 自动填充。")
    if integer:
        require((values <= 2**53 - 1).all() and np.equal(values, np.floor(values)).all(),
                f"{item}需要未经归一化或对数变换的原始整数计数，请检查表达层。")


def read_csv_matrix(file, integer):
    blocks, rows, batch = [], [], []
    with file.open("r", encoding="utf-8-sig", newline="") as stream:
        reader = csv.reader(stream, strict=True)
        header = next(reader, [])
        genes = identifiers(header[1:], f"{file.name} 的基因名")
        block_size = max(1, min(4096, 500000 // len(genes)))

        def flush():
            a = np.asarray(batch, dtype=np.float64)
            start = len(rows) - len(a) + 2
            check_values(a, f"{file.name} 第 {start}–{len(rows)+1} 行", integer)
            blocks.append(sparse.csr_matrix(a))
            batch.clear()

        for row in reader:
            require(len(row) == len(header), f"{file.name} 第 {reader.line_num} 行列数不对。")
            rows.append(row[0])
            try:
                batch.append(np.asarray(row[1:], dtype=np.float64))
            except ValueError:
                raise InputError(f"{file.name} 第 {reader.line_num} 行有空值或非数字，首列之外只能是表达量。")
            if len(batch) == block_size:
                flush()
        if batch:
            flush()
    ids = identifiers(rows, f"{file.name} 首列 ID")
    return sparse.vstack(blocks, format="csr"), ids, genes


POSITION_HEADER = ["barcode", "in_tissue", "array_row", "array_col",
                   "pxl_row_in_fullres", "pxl_col_in_fullres"]


def read_sidecar(path, ids, source):
    """Always join by ID. Only a 10x positions file may contain non-tissue extras."""
    if not path:
        return pd.DataFrame(index=ids), False
    with path.open("r", encoding="utf-8-sig", newline="") as stream:
        reader = csv.reader(stream, strict=True)
        header = next(reader, [])
        require(len(header) >= 2, f"请检查 {path.name} 表头和逗号分隔符。")
        positions = source == "query" and header[:6] == POSITION_HEADER
        rows = []
        if source == "query" and len(header) == 6 and header[1] in ("0", "1"):
            positions, rows, header = True, [header], POSITION_HEADER
        columns = identifiers(header[1:], f"{path.name} 列名")
        for row in reader:
            require(len(row) == len(header), f"{path.name} 第 {reader.line_num} 行列数不对。")
            rows.append(row)
    index = identifiers([r[0] for r in rows], f"{path.name} 首列 ID")
    frame = pd.DataFrame([r[1:] for r in rows], columns=columns, index=index)
    if positions:
        flags = frame["in_tissue"]
        require(flags.isin(("0", "1")).all(), "位置表的 in_tissue 必须为 0 或 1。")
        frame = frame.loc[flags == "1"].rename(columns={"pxl_col_in_fullres": "x",
                                                         "pxl_row_in_fullres": "y"})
        require(frame.columns.is_unique, "位置表同时提供了两套坐标，请保留一套。")
    missing, extra = ids.difference(frame.index), frame.index.difference(ids)
    if len(missing) or len(extra):
        raise InputError(f"{path.name} 与表达矩阵 ID 不匹配，缺 {len(missing)} 个，多 {len(extra)} 个。"
                         "请逐一对应条码及后缀，10x 位置表只核对 in_tissue=1。")
    return frame.loc[ids], positions


def check_hdf(file):
    """Inspect links without dereferencing non-local resources or reading obs labels."""
    seen, active = set(), set()
    pending = [(file, False)]
    while pending:
        group, leaving = pending.pop()
        addr = h5py.h5o.get_info(group.id).addr
        if leaving:
            active.remove(addr)
            seen.add(addr)
            continue
        require(addr not in active, "HDF5 文件中含循环的组链接。")
        if addr in seen:
            continue
        active.add(addr)
        pending.append((group, True))
        for key in group:
            require(isinstance(group.get(key, getlink=True), h5py.HardLink),
                    "不支持 HDF5 外链或软链接，请导出独立的数据文件。")
            child = group[key]
            if isinstance(child, h5py.Group):
                pending.append((child, False))
            elif isinstance(child, h5py.Dataset):
                require(not child.is_virtual and not child.external,
                        "不支持使用外部文件或虚拟数据集的 HDF5。")
            else:
                raise InputError("HDF5 中含不支持的对象。")


def key_name(key):
    require(isinstance(key, str) and key and key not in (".", "..")
            and not any(c in key for c in ("/", "\\", "\0")), "表达层或列名无效，请只填字段名。")
    return key


def read_ids(group):
    col = key_name(text(group.attrs.get("_index", "_index")))
    require(col in group, f"H5AD {group.name} 缺少行索引。")
    return identifiers(ad.io.read_elem(group[col]), f"H5AD {group.name} 索引")


def read_h5_counts(node, shape, label, integer):
    """Avoid loading a whole dense matrix alongside its CSR copy."""
    if isinstance(node, h5py.Dataset):
        require(node.shape == shape, f"{label} 维度与行列标识不一致。")
        step = max(1, 1000000 // shape[1])
        blocks = []
        for start in range(0, shape[0], step):
            block = node[start:start + step, :]
            check_values(block, label, integer)
            blocks.append(sparse.csr_matrix(block))
        return sparse.vstack(blocks, format="csr")
    require(text(node.attrs.get("encoding-type", "")) in ("csr_matrix", "csc_matrix")
            or text(node.attrs.get("h5sparse_format", "")) in ("csr", "csc"),
            f"{label} 需要二维矩阵或 CSR、CSC 稀疏矩阵。")
    values = ad.io.read_elem(node)
    values.check_format(full_check=True)
    check_values(values.data, label, integer)
    return sparse.csr_matrix(values)


def read_10x(handle, ref_names, mode, warnings):
    require("matrix" in handle, "请上传 10x 的 filtered_feature_bc_matrix.h5。")
    m = handle["matrix"]
    shape = tuple(int(n) for n in m["shape"][:])
    ids = identifiers(m["barcodes"].asstr()[:], "10x 条码")
    features = m["features"]
    require(len(shape) == 2 and shape == (len(features["name"]), len(ids)),
            "10x 的基因数或条码数与矩阵维度不符。")
    # 10x stores genes-by-spots in CSC order, i.e. spots-by-genes in CSR order.
    matrix = sparse.csr_matrix((m["data"][:], m["indices"][:], m["indptr"][:]),
                               shape=shape[::-1])
    matrix.check_format(full_check=True)
    check_values(matrix.data, "10x 表达矩阵", True)
    keep = np.ones(shape[0], dtype=bool)
    if "feature_type" in features:
        keep = features["feature_type"].asstr()[:] == "Gene Expression"
        require(keep.shape == (shape[0],) and keep.any(), "10x 文件中找不到 Gene Expression。")
        if not keep.all():
            warnings.append("10x 输入仅使用 Gene Expression，未导入蛋白等其他通道。")
    names = identifiers(features["name"].asstr()[:][keep], "10x 基因名", unique=False)
    symbols = identifiers(features["id"].asstr()[:][keep], "10x 基因 ID") if "id" in features else None

    def axis(ix):
        return ix.str.upper() if mode == "reference" else ix

    def overlap(ix):
        return len(axis(ix).intersection(axis(ref_names)))

    if symbols is not None and overlap(symbols) > overlap(names):
        names = symbols
        warnings.append("10x 基因 ID 与参考匹配更多，已采用 features/id，请用同一套标识填写目标基因。")
    else:
        ambiguous = axis(names).duplicated(keep=False)
        if ambiguous.any():
            # Do not arbitrarily keep a first hit or aggregate multiple feature IDs.
            require(symbols is not None, "10x 基因名重复且没有唯一 ID，请先整理特征表。")
            names = pd.Index(np.where(ambiguous, symbols, names))
            require(axis(names).is_unique, "10x 特征仍存在重名，请先核对唯一的基因标识。")
            warnings.append(f"10x 中有 {int(ambiguous.sum())} 个重名条目，均保留为原生 ID，"
                            "不会凭名称任选或合并。")
    return matrix[:, keep], ids, names

def settings(config):
    task, mode = config.get("task"), config.get("mode")
    modes = {"annotate": ("reference", "transfer"), "enhance": ("counts", "percell", "projection")}
    require(task in modes and mode in modes[task], "请选择与任务对应的处理模式。")
    require(str(config.get("seed", 42)) == "42", "此版使用固定随机种子 42。")
    if task == "annotate":
        allowed = ("auto",) if mode == "transfer" else ("auto", "expression", "frequency")
        require(config.get("calibration", "auto") in allowed, "请选择适用于当前注释模式的校准方式。")
    else:
        genes = config.get("genes")
        require(isinstance(genes, list) and genes and all(
            isinstance(s, str) and not s.startswith("-") for s in genes),
            "请填写要恢复的基因名，不能以连字符开头。")
        identifiers(genes, "目标基因")
    return {field: key_name(config.get(option) or field) for option, field in [
        ("label_key", "cell_type"), ("section_key", "section"), ("cells_key", "n_cells"),
        ("donor_key", "donor"), ("xy_key", "spatial")]}


def read_matrix(path, source, config, fields, ref_names, warnings):
    is_ref, mode = source == "reference", config["mode"]
    integer = is_ref or mode != "percell"
    layer = key_name(config.get(source + "_layer") or "auto")
    meta = {}
    need = ["cell_type"] if is_ref else ["section"]
    if mode == "transfer":
        need += ["donor", "section"] if is_ref else ["donor"]
    if not is_ref and mode == "counts":
        need.append("n_cells")
    require(len({fields[k] for k in need}) == len(need), "各项元数据必须对应不同的列。")
    if path.suffix == ".csv":
        require(layer in ("auto", "X", "counts"), "CSV 只有一个表达矩阵，表达层请选择自动。")
        matrix, ids, genes = read_csv_matrix(path, integer)
    else:
        with h5py.File(path, "r") as f:
            check_hdf(f)
            if path.suffix == ".h5":
                require(layer in ("auto", "X", "counts"), "10x H5 请使用自动表达层。")
                matrix, ids, genes = read_10x(f, ref_names, mode, warnings)
            else:
                require("obs" in f and "var" in f, f"{path.name} 缺少 obs 或 var。")
                ids, genes = read_ids(f["obs"]), read_ids(f["var"])
                if layer == "auto":
                    layer = "counts" if "layers/counts" in f else "X"
                    if not integer and layer == "counts":
                        warnings.append("空间表达层已自动选择 counts。请确认该层存放每细胞均值，"
                                        "若它存放每点总计数，请指定均值层或改用计数模式。")
                node = "X" if layer == "X" else "layers/" + layer
                require(node in f, f"{path.name} 缺少表达层 {layer}。")
                matrix = read_h5_counts(f[node], (len(ids), len(genes)),
                                        f"{path.name} 的 {layer} 层", integer)
                for name in need:
                    key = fields[name]
                    if key in f["obs"]:
                        meta[name] = ad.io.read_elem(f["obs"][key])
                coord_key = "obsm/" + fields["spatial"]
                if (not is_ref or mode == "transfer") and coord_key in f:
                    meta["xy"] = ad.io.read_elem(f[coord_key])
    require(matrix.shape == (len(ids), len(genes)), f"{path.name} 表达矩阵维度与行列标识不一致。")
    matrix.check_format(full_check=True)
    # Preserve precision, integer count sums and zeros even when the source uses small integer dtypes.
    if integer:
        matrix = matrix.astype(np.int64, copy=False)
    matrix.sum_duplicates()
    matrix.eliminate_zeros()
    check_values(matrix.data, path.name, integer)
    require(matrix.nnz, f"{path.name} 表达矩阵全为零。")
    return ad.AnnData(matrix, obs=pd.DataFrame(index=ids), var=pd.DataFrame(index=genes)), meta, need


def normalize(path, sidecar, source, config, fields, ref_names, warnings, prepared=None):
    obj, embedded, needed = prepared if prepared is not None else read_matrix(path, source, config, fields, ref_names, warnings)
    meta, positions = read_sidecar(sidecar, obj.obs_names, source)
    mode = config["mode"]
    is_ref = source == "reference"
    label = "参考" if is_ref else "空间"
    for name in needed:
        key = fields[name]
        options = []
        if name in embedded:
            options.append(embedded[name])
        if key in meta:
            options.append(meta[key])
        if not options:
            if name == "section" and mode != "transfer":
                if not is_ref:
                    obj.obs["section"] = "1"
                continue
            if name == "donor" and not is_ref:
                warnings.append("空间数据未含供体编号，请确认待预测供体与所有训练供体相互独立。")
                continue
            hint = {"cell_type": "请在参考 obs 或标签 CSV 中提供每个细胞的类型。",
                    "n_cells": "局部计数恢复需要每点实测细胞数，若没有可改用仅投影。",
                    "donor": "请提供训练供体编号。",
                    "section": "请提供每行所属的切片编号。"}
            raise InputError(f"{label}数据缺少 {key} 列。{hint[name]}")
        for values in options:
            if name == "n_cells":
                try:
                    values = np.asarray(values, dtype=float)
                except (ValueError, TypeError):
                    raise InputError(f"{key} 应为每个点的正整数细胞数。")
                require(np.isfinite(values).all() and (values >= 1).all() and
                        (values < 2**53).all() and np.equal(values, np.floor(values)).all(),
                        f"{key} 应为每个点的正整数细胞数，不能为零或缺失。")
                values = values.astype(np.int64)
            else:
                values = identifiers(values, f"{label}数据的 {key}", unique=False).to_numpy()
            require(values.shape == (obj.n_obs,), f"{key} 与表达矩阵行数不一致。")
            require(name not in obj.obs or np.array_equal(obj.obs[name].to_numpy(), values),
                    f"{label} H5AD 的 {key} 与另传的表格不一致，请核对后只保留一套。")
            obj.obs[name] = values

    if not is_ref or mode == "transfer":
        sources = []
        if "xy" in embedded:
            sources.append(embedded["xy"])
        if "x" in meta or "y" in meta:
            require("x" in meta and "y" in meta, f"{label}坐标表须同时提供 x 和 y 列。")
            sources.append(meta[["x", "y"]])
        if mode == "transfer" and not is_ref:
            require(not positions and (prepared is not None or path.suffix != ".h5"),
                    "切片训练的目标应为整数网格，10x 像素坐标不能直接使用。请先整理网格或选参考注释。")
        require(sources or mode == "reference",
                f"{label}缺少坐标，请提供 obsm 中的 {fields['spatial']} 或含 ID、x、y 的 CSV。")
        if not sources:
            warnings.append("未提供坐标，按参考表达完成注释，跳过空间平滑和组织位置图。")
        for values in sources:
            if isinstance(values, pd.DataFrame):
                require(values.index.astype(str).equals(obj.obs_names), f"{label}坐标行名或顺序与表达矩阵不符。")
            try:
                xy = np.asarray(values, dtype=float)
            except (ValueError, TypeError):
                raise InputError(f"{label}的 x、y 坐标必须是数字。")
            require(xy.shape == (obj.n_obs, 2) and np.isfinite(xy).all(),
                    f"{label}需要每行两列有效坐标，不得有缺失。")
            require("spatial" not in obj.obsm or np.array_equal(obj.obsm["spatial"], xy),
                    f"{label}数据和外部坐标表不一致，请确认所用坐标及比例。")
            group = [obj.obs["section"], xy[:, 0], xy[:, 1]]
            if is_ref:
                group.insert(0, obj.obs["donor"])
            require(pd.MultiIndex.from_arrays(group).is_unique,
                    f"{label}同一切片中坐标重复，请检查坐标，或用 {fields['section']} 区分切片。")
            obj.obsm["spatial"] = xy
    obj.layers["counts"] = obj.X
    return obj

def check_transfer(ref, query, r, config):
    try:
        width = float(config.get("grid_width"))
    except (TypeError, ValueError):
        raise InputError("请填写训练网格边长，单位与参考坐标一致。")
    require(np.isfinite(width) and width > 0, "网格边长应为有限正数。")
    xy = query.obsm["spatial"]
    require(np.array_equal(xy, np.rint(xy)) and (np.abs(xy) < 2**53).all(),
            "切片训练模式要求目标坐标为整数网格编号，请勿直接上传原始物理坐标。")
    donors = set(ref.obs["donor"])
    require(len(donors) >= 2, "需要至少两位独立的空间训练供体。")
    if "donor" in query.obs:
        require(donors.isdisjoint(query.obs["donor"]), "训练供体与待预测供体编号有重叠，请检查留出设置。")
        del query.obs["donor"]
    coords = ref.obsm["spatial"]
    require((np.abs(coords / width) < 2**53).all(), "请检查网格边长与参考坐标单位。")
    positive = np.asarray(r.sum(axis=1)).ravel() > 0
    # Check the same four training origins as donors.training_grids, without densifying counts.
    for offset in ((0, 0), (.5, 0), (0, .5), (.5, .5)):
        ij = np.floor((coords + np.asarray(offset) * width) / width)
        keys = [ref.obs["donor"], ref.obs["section"], ij[:, 0], ij[:, 1]]
        groups = pd.Series(positive, index=ref.obs_names).groupby(keys, sort=False)
        ok = (groups.size() >= 5) & groups.any()
        require(set(ok[ok].index.get_level_values(0)) == donors,
                "至少一位训练供体在平移网格后没有合格网格。请核对边长与坐标单位，"
                "每位供体在四个起点都需至少一个含 5 个细胞且有共有基因计数的网格。")


def check_annotation(ref, query, config, warnings):
    # Load the shipped panel selector directly, without starting neural training or torch.
    module = Path(__file__).parent / "src" / "spaanno" / "annotation" / "inputs.py"
    spec = importlib.util.spec_from_file_location("spaanno_gui_panel", module)
    inputs = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(inputs)
    r_data = inputs.Counts(ref.X, ref.obs_names, ref.var_names, ref.obs["cell_type"].to_numpy(str))
    q_data = inputs.Counts(query.X, query.obs_names, query.var_names)
    transfer = config["mode"] == "transfer"
    minimum = 25 if transfer else 8
    if not transfer:
        require(query.var_names.str.upper().is_unique,
                "空间基因名忽略大小写后出现重复，请先统一基因标识。")
        if not ref.var_names.str.upper().is_unique:
            warnings.append("参考基因名有大小写歧义，相应条目不会用于参考注释。")
    try:
        r, _, common, _, populations = inputs.align(r_data, q_data, transfer, minimum=minimum)
    except ValueError as exc:
        if "no shared" in str(exc):
            raise InputError("未匹配到共有基因，请核对物种、基因命名方式及矩阵方向。")
        if "annotated types" in str(exc):
            raise InputError(f"共有基因上的有效参考细胞不足。至少两种类型需各有 {minimum} 个非零细胞。"
                             "请核对物种、基因标识和参考标签。")
        raise InputError("至少需要两个空间点，且每个点在有效共有基因上的总计数都需大于零。"
                         "请检查基因标识、矩阵方向与全零行，程序不会自动删除点。")
    if transfer:
        check_transfer(ref, query, r, config)
    skipped = sorted(set(ref.obs["cell_type"]) - set(populations))
    if skipped:
        warnings.append(f"有 {len(skipped)} 个参考类别为保留标签或未达到 {minimum} 个有效细胞，"
                        f"不会单列预测（如 {'、'.join(skipped[:3])}）。")
    return len(common), []


def check_expression(ref, query, config, warnings):
    targets = pd.Index(config["genes"])
    absent = targets[~targets.isin(ref.var_names)]
    if len(absent):
        raise InputError("参考数据中找不到目标基因 " + "、".join(absent[:6]) + "。请检查名称与大小写。")
    shared = ref.var_names.intersection(query.var_names)
    fit = shared.difference(targets)
    require(len(fit), "排除目标基因后没有可拟合的共有基因。表达恢复按基因名精确匹配，请检查大小写。")
    ridx, qidx = ref.var_names.get_indexer(fit), query.var_names.get_indexer(fit)
    require(ref.X[:, ridx].nnz > 0, "参考在非目标共有基因上全为零，无法拟合。")
    sums = np.asarray(query.X[:, qidx].sum(axis=1)).ravel()
    if np.any(sums == 0):
        warnings.append(f"{int((sums == 0).sum())} 个点在非目标共有基因上全为零，仍保留全部点。")
    measured = targets.isin(query.var_names)
    if config["mode"] == "projection":
        warnings.append("仅输出参考投影，不使用邻域观测进行残差校正。")
    else:
        if not measured.all():
            warnings.append(f"有 {int((~measured).sum())} 个目标基因未在空间矩阵中测量，只输出参考投影。")
        if measured.any():
            require(query.obs["section"].value_counts().min() > 1,
                    "局部恢复需要每张切片至少两个点，保证留出后仍有可用观测。")
            cols = query.var_names.get_indexer(targets[measured])
            zeros = np.asarray(query.X[:, cols].sum(axis=0)).ravel() == 0
            if zeros.any():
                warnings.append(f"{int(zeros.sum())} 个目标基因在空间矩阵中整列为零，按已测零值处理。")
    return len(shared), [{"name": g, "measured": bool(m)} for g, m in zip(targets, measured)]


def prepare(job):
    cfg_file = find_one(job, ["config.json"], True)
    config = json.loads(cfg_file.read_text(encoding="utf-8-sig"))
    require(isinstance(config, dict), "缺少任务配置。")
    fields = settings(config)
    qc=None
    if (job/'input_plan.json').is_file():
        from folder_prepare import folder
        warnings = []
        ref, query, qc = folder(job, config, warnings)
    else:
        ref_file = find_one(job, ["ref_in.h5ad", "ref_in.csv"], True)
        query_file = find_one(job, ["query_in.h5ad", "query_in.csv", "query_in.h5"], True)
        labels = find_one(job, ["labels.csv"])
        coords = find_one(job, ["coords.csv", "tissue_positions.csv", "tissue_positions_list.csv"])
        warnings = []
        ref = normalize(ref_file, labels, "reference", config, fields, None, warnings)
        query = normalize(query_file, coords, "query", config, fields, ref.var_names, warnings)
        if (job/'preprocessing.json').exists():
            base=json.loads((job/'preprocessing.json').read_text(encoding="utf8"))
            qc={k:base[k] for k in ('reference','query')}
            qc['reused']=True
    check = check_annotation if config["task"] == "annotate" else check_expression
    shared, genes = check(ref, query, config, warnings)
    counts = ref.obs["cell_type"].value_counts()
    report = {"spots": int(query.n_obs), "cells": int(ref.n_obs), "shared": int(shared),
              "types": {str(k): int(v) for k, v in counts.items()},
              "sections": int(query.obs["section"].nunique()), "spatial": "spatial" in query.obsm,
              "genes": genes, "warnings": warnings}
    if qc: report["preprocessing"]=qc
    # Stage all files before publication. The report is the last commit marker.
    outputs = ["reference.h5ad", "query.h5ad", "report.json"]
    with TemporaryDirectory(prefix="prepare-", dir=job) as stage:
        root = Path(stage)
        ref.write_h5ad(root / outputs[0], compression="lzf")
        query.write_h5ad(root / outputs[1], compression="lzf")
        (root / outputs[2]).write_text(json.dumps(report, ensure_ascii=False, allow_nan=False, indent=2),
                                      encoding="utf-8")
        for name in outputs:
            dest = job / name
            require(not os.path.lexists(dest) or (not is_link(dest) and dest.is_file()),
                    f"输出文件 {name} 已存在且不是普通文件。")
        for name in outputs:
            os.replace(root / name, job / name)
    if (job/'input_plan.json').is_file():
        import shutil
        for full,raw in [('reference.h5ad','ref_in.h5ad'),('query.h5ad','query_in.h5ad')]:
            try:os.link(job/full,job/raw)
            except OSError:shutil.copyfile(job/full,job/raw)
    return report


def main():
    if len(sys.argv) != 2:
        sys.exit("用法 python -B prepare.py JOBDIR")
    job = Path(sys.argv[1]).absolute()
    if any(is_link(p) for p in (*reversed(job.parents), job)) or not job.is_dir():
        sys.exit("请选择真实的本地任务文件夹，不能使用符号链接。")
    try:
        report = prepare(job)
    except InputError as exc:
        error = str(exc)
    except (csv.Error, UnicodeError):
        error = "表格或标识无法解码，请将 CSV 另存为 UTF-8 逗号分隔格式并检查引号。"
    except ValueError as exc:
        error = str(exc)[:500] or "无法读取所选输入。"
    except MemoryError:
        error = "可用内存不足，请先关闭占用大量内存的应用，或使用稀疏 H5AD。"
    except OSError as exc:
        error = ("存储空间不足，请清理磁盘后重试。" if exc.errno == 28 else
                 "读取或写入失败，请检查文件是否完整、未被占用，H5AD 是否采用内置压缩格式。")
    except Exception as exc:
        error = f"导入失败（{type(exc).__name__}）。请检查任务设置、矩阵维度、H5AD 结构或 10x 文件版本。"
    else:
        print(json.dumps(report, ensure_ascii=True, allow_nan=False))
        return
    with TemporaryDirectory(prefix="issue-", dir=job) as stage:
        note = Path(stage) / "error.txt"
        note.write_text(error, encoding="utf-8")
        os.replace(note, job / "error.txt")
    print(error, file=sys.stderr)
    sys.exit(1)


if __name__ == "__main__":
    main()
