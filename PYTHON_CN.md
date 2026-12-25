[English](PYTHON.md) · [返回首页](README_CN.md) · [Jupyter 笔记本](examples/SpaAnno_CN.ipynb) · [CSV 与数组接口](REFINE_CN.md)

# 在合成组织上绘制细胞类型与基因表达的分布

顺次运行下面的单元格。第一个示例有 216 个参考细胞和 54 个空间点位。第二个示例用部分实测值校正一幅含 361 个点位的表达图。两组数据均为合成数据，在 CPU 上即可完成。

在仓库根目录的 Python 3.12 环境中运行 `python -m pip install . jupyterlab matplotlib` 和 `python -m jupyterlab`，选择同一环境作为内核。再次执行第一格会创建一个新的结果目录。

```python
from pathlib import Path
from tempfile import mkdtemp
import subprocess
import sys

import anndata as ad
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

here = Path.cwd().resolve()
root = next(d for d in (here, *here.parents) if (d / "examples/make_demo.py").is_file())
out = Path(mkdtemp(prefix="spaanno-example-"))

def run(*args):
    result = subprocess.run([sys.executable, *map(str, args)], text=True, capture_output=True)
    if result.returncode:
        raise RuntimeError(result.stderr or result.stdout)

run(root / "examples/make_demo.py", "--out-dir", out)
ref = ad.read_h5ad(out / "reference.h5ad")
st = ad.read_h5ad(out / "spatial.h5ad")
print("Reference:", ref.shape, "Spatial:", st.shape)
print("Only in the reference:", ref.var_names.difference(st.var_names).tolist())
```

```text
Reference: (216, 145) Spatial: (54, 144)
Only in the reference: ['REF_ONLY']
```

## 估计各点位的细胞组成

参考数据含细胞类型标签，目标切片提供计数和坐标。通过当前 Python 解释器调用去卷积命令，再按点位编号对齐结果。每行的细胞类型比例之和应为 1。

```python
run("-m", "spaanno", "annotate",
    "--reference", out / "reference.h5ad", "--query", out / "spatial.h5ad",
    "--backend", "cpu", "--output", out / "annotation")
fractions = pd.read_csv(out / "annotation/fractions.csv", index_col=0).loc[st.obs_names]
assert np.allclose(fractions.sum(axis=1), 1)
print(fractions.head(3).round(3).to_string())
```

```text
Type_A  Type_B  Type_C
spot                            
spot_0_0   0.678   0.235   0.087
spot_1_0   0.683   0.238   0.079
spot_2_0   0.640   0.259   0.102
```

## 预测空间面板未测的基因

`REF_ONLY` 只在参考细胞中测得。SpaAnno 将其表达量投影到同一组空间点位。左图显示细胞比例，右图显示预测的每细胞表达量，两者使用各自的色标。

```python
from spaanno.enhancement.workflow import enhance

prediction = enhance(ref, st, genes=["REF_ONLY"], projection_only=True, backend="cpu")
assert prediction.obs_names.equals(st.obs_names)
assert not prediction.var["used_for_mapping"].any()
a = fractions["Type_A"].to_numpy()
b = np.asarray(prediction.X).ravel()
xy = st.obsm["spatial"]
fig, axes = plt.subplots(1, 2, figsize=(9.3, 3.6), layout="constrained")
for ax, values, title, cmap in zip(
    axes, (a, b), ("Type A  /  fraction", "REF_ONLY  /  expression per cell"),
    ("Blues", "viridis"),
):
    dots = ax.scatter(*xy.T, c=values, cmap=cmap, s=620, marker="h", linewidths=0)
    ax.set(xlim=(-0.7, 8.7), ylim=(-0.7, 5.7), aspect="equal")
    ax.set_title(title, loc="left", fontsize=12, pad=13, color="#17334f")
    ax.axis("off")
    fig.colorbar(dots, ax=ax, shrink=0.73, fraction=0.05)
plt.show()
```

![细胞类型比例与未测基因的预测表达](docs/assets/python.png)

## 用模拟数据的已知比例检查结果

这一步才读取模拟数据的已知比例。逐点计算各类细胞比例绝对误差之和的一半，即总变差距离，再对 54 个点位取平均。

```python
truth = pd.read_csv(out / "known_fractions.csv", index_col=0).loc[fractions.index, fractions.columns]
tv = 0.5 * (truth - fractions).abs().sum(axis=1)
print(f"Mean total variation on the example: {tv.mean():.4f}")
```

```text
Mean total variation on the example: 0.0237
```

## 校正其他方法给出的表达预测

切换到第二个示例。四份 CSV 分别提供点位坐标、非目标基因的计数、各点位的表达预测，以及两个目标基因的部分实测值。空白代表缺测，0 是实测值。两个基因的实测位置不同。

```python
from spaanno_refine import refine_tables

folder = root / "examples/refine"
target = out / "corrected"
report = refine_tables(folder, target)
measured = pd.read_csv(folder / "observed.csv", index_col=0)
completed = pd.read_csv(target / "completed.csv", index_col=0).loc[measured.index, measured.columns]
seen = measured.notna().to_numpy()
assert np.isfinite(completed.to_numpy()).all()
assert np.allclose(completed.to_numpy()[seen], measured.to_numpy()[seen])
print("Measured:", report["measured_entries"], "Updated:", report["updated_entries"])
print(completed.head(3).round(3).to_string())
```

```text
Measured: 178 Updated: 544
       GeneA  GeneB
site               
s0000  2.000  1.000
s0001  2.473  1.052
s0002  2.000  1.134
```

## 查看输出

打开 `out / "corrected" / "comparison.svg"`，在相同色标下查看校正前后的表达图。`completed.csv` 保留实测值并填补空缺，`change.csv` 记录各缺测点的预测变化。运行 `str(out)` 可查看临时目录，请将要保留的结果复制到长期保存的位置。

试用自己的数据时，将 `folder` 换成存放四份 CSV 的目录，确认预测值和实测值使用相同的线性单位，并指定新的输出路径。
