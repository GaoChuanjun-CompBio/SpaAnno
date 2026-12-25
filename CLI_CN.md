# 命令行指南

[首页](README_CN.md) · [English](CLI.md) · [安装说明](SETUP_CN.md) · [算法原理](METHODS_CN.md)

请在已安装 SpaAnno 的环境中运行命令，每次指定新的输出路径。若希望从文件夹自动识别数据，请使用[图形工作台](WORKBENCH_CN.md)。

## 准备 AnnData 文件

| 字段 | 参考数据 | 目标空间数据 |
|---|---|---|
| 行 | 单个细胞 | 点位、网格或分割后的细胞 |
| 列 | `var_names` 中唯一的基因标识 | 相同物种、可匹配的基因标识 |
| 计数 | 非负整数 RNA 原始计数 | 去卷积使用原始计数。表达重建按下文选择一种计数单位。 |
| 标签 | `obs["cell_type"]` | 无需目标点位的细胞类型标签 |
| 坐标 | 加用标注切片时需要 | 两列 `obsm["spatial"]`。仅使用参考细胞标签做去卷积时可省略。 |
| 切片编号 | 加用标注切片时需要 | 多张切片用 `obs["section"]` 区分。在 `enhance` 中加上 `--section-key section`。 |

行名须唯一且非空。`annotate` 默认读取 `counts` 层。原始计数在 `X` 中时，按需指定 `--reference-layer X --query-layer X`。`enhance` 优先读取 `layers["counts"]`，否则读取 `X`。对数归一化的表达量、染色强度和病理标注均不可作为原始基因计数输入。

两个坐标轴须使用相同的计量单位，同一切片内坐标应唯一。Visium 的错列阵列请用物理坐标或等比例图像坐标。拟合前先统一基因编号。仅参考细胞标签模式会统一基因名大小写，表达重建和加用标注切片模式按原始标识精确匹配。

## Annotate

使用带细胞类型标签的单细胞参考估计点位细胞比例。

```sh
spaanno annotate --reference reference.h5ad --query query.h5ad --output results_annotation
```

若标签列采用其他名称，请设置 `--label-key`。提供目标坐标时，模型可在切片内进行局部平滑。结果包含以下文件。

| 文件 | 内容 |
|---|---|
| `fractions.csv` | 每个点位中各类细胞的比例，每行合计为 1。 |
| `annotations.csv` | 占比最高的细胞类型及其比例。这个比例描述细胞组成。 |
| `run.json` | 参考匹配、校准方式和运行环境信息。 |

### 加用其他样本的标注切片

```sh
spaanno annotate --reference training_cells.h5ad --query heldout_grids.h5ad --spatial-donors --grid-width 100 --output results_transfer
```

使用至少两个独立于目标样本的标注训练样本。参考数据需含 `donor`、`section`、`cell_type` 三列和物理坐标 `obsm["spatial"]`。目标计数须按相同的网格边长汇总，保留切片编号，并在 `obsm["spatial"]` 中提供**整数网格下标**。示例中的 100 与参考坐标使用相同的计量单位。模型将参考估计与不同网格起点下的训练结果合并。

## Enhance

每次运行选择下列一种计数方式。若参考标签列名不同，请指定 `--cell-type-key`。

| 空间数据 | 参数 |
|---|---|
| 点位包含多个细胞且有实测的正整数细胞数 | `--cells-per-spot-key n_cells` |
| 已分割的单细胞或已换算为每细胞的线性表达量 | `--per-cell` |
| 只做参考投影 | `--projection-only` |

```sh
spaanno enhance --reference reference.h5ad --query query.h5ad --cells-per-spot-key n_cells --output enhanced.h5ad
spaanno enhance --reference reference.h5ad --query mean_per_cell.h5ad --per-cell --output enhanced_per_cell.h5ad
spaanno enhance --reference reference.h5ad --query query.h5ad --projection-only --output projected.h5ad
```

整张切片上未测的基因采用参考投影。部分点位有实测表达量时，可以利用同片邻近点位的残差恢复缺测值。实测为零也是有效测量。

### 对已测基因做留出验证

```sh
spaanno enhance --reference reference.h5ad --query query.h5ad --cells-per-spot-key n_cells --section-key section --fold-key fold --genes SPP1 CD68 --output masked.h5ad
```

`section` 和 `fold` 是目标数据 `obs` 中的切片编号列和折号列。预测基因必须存在于参考数据中，不能列入 `--fit-genes`。默认每类最多抽取 12 个参考细胞，最多选取 256 个高变基因用于拟合。未限定输出时，结果也可能包含拟合基因。评估预测能力时请使用留出基因。

连续区块遮蔽时，将目标区块和缓冲带划入同一测试折，只在区块内部评分。参见[合成切片上的校验示例](examples/check_regional.py)。

## Refine

已有表达预测图且部分点位测过目标基因时，可以直接用 CSV 文件完成一次局部校正。该命令在 CPU 上运行。

```sh
spaanno refine --example example_input
spaanno refine --input example_input --out-dir example_result
```

[四份输入表的准备方法与 Python 接口](REFINE_CN.md)

## 检查运行环境

```sh
spaanno --version
spaanno doctor
spaanno annotate --help
spaanno enhance --help
spaanno refine --help
python -m unittest discover -s tests -v
```

在 CPU 环境下，可于源码目录运行 `python examples/check_device.py cpu report_cpu.json`。使用其他设备时，将 `cpu` 替换为 `cuda` 或 `directml`。需要复算时请记录实际检测到的设备。详见[安装说明](SETUP_CN.md)。
