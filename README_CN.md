![SpaAnno 空间转录组分析 · 合成皮层示例按预测占比最高的细胞类型着色](docs/assets/spaanno_cn.png)

<p align="center"><a href="README.md">English</a> &nbsp;·&nbsp; <strong>简体中文</strong> &nbsp;&nbsp; | &nbsp;&nbsp; <a href="WORKBENCH_CN.md">图形工作台</a> &nbsp;·&nbsp; <a href="CLI_CN.md">命令行</a> &nbsp;·&nbsp; <a href="PYTHON_CN.md">Python 教程</a> &nbsp;·&nbsp; <a href="METHODS_CN.md">算法原理</a> &nbsp;·&nbsp; <a href="https://doi.org/10.5281/zenodo.25646932">数据与代码</a></p>

# SpaAnno

**估计每个点位的细胞类型比例，预测空间面板未测的基因，或补全已有表达图中的缺测点。** 你可以在浏览器里查看一张切片的空间分布，也可以通过命令行批量处理样本。计算在本机完成。

**v1.0.0** &nbsp; / &nbsp; Python 3.11+ &nbsp; / &nbsp; CPU · CUDA · Windows DirectML &nbsp; / &nbsp; [MIT 许可](LICENSE)

## 根据手头的数据选择分析

| 已有数据 | 分析目标 | 入口 |
|:--|:--|:--|
| 空间计数矩阵和带细胞类型标签的单细胞参考 | 估计每个点位或网格中各类细胞的比例 | [`spaanno annotate`](CLI_CN.md#annotate) |
| 空间计数矩阵、坐标和带标签的单细胞参考 | 预测未测基因的空间表达，或恢复局部缺测的表达量 | [`spaanno enhance`](CLI_CN.md#enhance) |
| 已有预测图、坐标、其他基因的计数及部分点位的目标基因实测值 | 直接校正缺测点的预测，无需重新训练原模型 | [`spaanno refine`](REFINE_CN.md) |

组织边界两侧的点位虽然相邻，基因表达却可能相差很大。SpaAnno 用已测基因检验空间近邻和表达相似点位的预测能力，逐点决定两张图的权重。估计细胞比例时，SpaAnno 先判断细胞组成能解释多少组织与参考之间的表达差异，再选择合适的估计方式。有其他样本的标注切片时，还可以用这些切片训练模型。

## 安装

克隆仓库或解压源码包，在含有 `pyproject.toml` 的目录中运行安装命令。推荐使用 Python 3.12。

```sh
git clone https://github.com/GaoChuanjun-CompBio/SpaAnno.git
cd SpaAnno
```

**macOS 或 Linux**

```sh
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install .
spaanno doctor
```

**Windows 命令提示符（CMD）**

```bat
py -3.12 -m venv .venv
.venv\Scripts\activate.bat
python -m pip install .
spaanno doctor
```

所有示例均可在 CPU 上运行。GPU 配置、测试所用的依赖版本和 PowerShell 命令见[安装与设备选择](SETUP_CN.md)。

想边运行边看图？打开[分步 Python 教程](PYTHON_CN.md)或[配套 Jupyter 笔记本](examples/SpaAnno_CN.ipynb)。示例使用随包数据，无需下载组织矩阵。

## 在浏览器中查看切片

```sh
python workbench.py
```

先打开内置示例，选择细胞类型或基因查看空间分布。分析自己的数据时，点击**导入数据**，选择存有参考数据和空间计数矩阵的文件夹，核对自动识别的计数层、细胞标签与坐标。右上角可切换中英文。

[![本地工作台中的合成组织切片](docs/assets/home_cn.png)](WORKBENCH_CN.md)

[工作台使用指南](WORKBENCH_CN.md) &nbsp;·&nbsp; [输入格式](workbench/IMPORT_FORMATS_CN.md) &nbsp;·&nbsp; [多方法比较](workbench/OPTIONAL_CN.md)

## 试一试局部残差校正

沿用已有的预测图。SpaAnno 在有实测值的点位计算预测残差，结合点位距离和其他基因的表达相似性，校正同一切片上缺测点的预测。

```sh
spaanno refine --example example_input
spaanno refine --input example_input --out-dir example_result
```

![合成基因 GeneA 的原始预测、局部实测值与校正结果，三幅空间图共用色标](docs/assets/refine_cn.png)

*示例中的 GeneA 有 103 个实测点与 258 个缺测点。灰点表示该幅图未展示的点位。另一个基因的缺测位置不同。*

打开 `example_result/comparison.svg` 查看校正前后的变化。**`completed.csv`** 保留实测值并填补缺测值，**`change.csv`** 记录每个缺测点的预测值增减了多少。实测为零时应填 0，缺测时留空。

<details>
<summary><strong>在 Python 中调用同一校正步骤</strong></summary>

先生成上面的 `example_input`，再指定一个新的输出目录。

```python
from spaanno_refine import refine_tables

report = refine_tables("example_input", "result_from_python")
print(report["updated_entries"])  # 两个基因共校正 544 个缺测值
```

数组接口 `refine_projection`、遮蔽方式、缓冲带与切片编号见[局部校正指南](REFINE_CN.md)。

</details>

## 用单细胞参考运行两项分析

示例含 216 个参考细胞和 54 个空间点位，有一个基因只在参考数据中测得。细胞类型去卷积与空间基因表达重建可以独立运行。

```sh
python examples/make_demo.py --out-dir demo
spaanno annotate --reference demo/reference.h5ad --query demo/spatial.h5ad --output demo/annotation
spaanno enhance --reference demo/reference.h5ad --query demo/spatial.h5ad --cells-per-spot-key n_cells --output demo/enhanced.h5ad
python examples/check_demo.py --data-dir demo --fractions demo/annotation/fractions.csv --enhanced demo/enhanced.h5ad
```

在 `demo/annotation/fractions.csv` 中查看各点位的细胞类型比例，在 `demo/enhanced.h5ad` 中读取空间表达矩阵。只有最后一步检查结果时才读取模拟数据的已知细胞比例。

## 复现与引用

| 资料 | 内容 |
|:--|:--|
| [算法原理](METHODS_CN.md) | 双图定权、残差校正和细胞类型去卷积 |
| [示例](examples/) &nbsp;·&nbsp; [测试](tests/) | 生成合成数据、检查输出、诊断设备 |
| [Zenodo 论文复现归档](https://doi.org/10.5281/zenodo.25646932) | 图表底表、重绘脚本、基准评测方案及软件快照 |
| [常见问题](SETUP_CN.md#troubleshooting) &nbsp;·&nbsp; [参与贡献](CONTRIBUTING_CN.md) | 安装排错与问题反馈 |

使用软件时请引用 **SpaAnno contributors. SpaAnno, version 1.0.0**（[代码仓库](https://github.com/GaoChuanjun-CompBio/SpaAnno)、[CITATION.cff](CITATION.cff)）。使用论文底表或复现流程时，请同时引用 [Zenodo 复现归档](https://doi.org/10.5281/zenodo.25646932)。

SpaAnno 采用 [MIT 许可](LICENSE)。可选的对照算法和第三方数据沿用各自的许可与引用要求。
