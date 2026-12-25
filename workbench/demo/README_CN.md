*[English Demo Guide (README.md)](README.md)*

# 虚拟皮层切片 · Synthetic cortical section

这组人工数据用于练习导入、运行和读图。所有点位、细胞和分子计数均由程序模拟，无真实患者或实验组织。示例不参加论文基准，不能用于评价准确率或推断基因的生物学特异性。

## 如何体验

1. 选择 `ref_in.h5ad` 作为参考，选择 `query_in.h5ad` 作为空间数据，计数层使用 `counts`。
2. 估计细胞组成时，使用仅带参考细胞标签的模式，标签字段为 `cell_type`。每个点位含 12 至 22 个模拟细胞，可比较各类型比例，或查看占比最大的类型。最大占比不代表标签的正确概率。
3. 尝试恢复 `CUX2` 等实测基因。输入为点位总计数，使用 `n_cells` 转换为每细胞计数。实测零值仍表示有效观测。
4. 另选 `MBP` 做整基因投影。这个基因仅在参考中出现，切片没有可用于局部校正的同基因观测，无法对照切片实测值。
5. 皮层示例只有一份参考和一张查询切片。体验带标注训练切片的模式，请选择「加用已标注的空间切片」。换用另一组模拟输入时，参考文件是 `sections/ref_in.h5ad`，空间文件是 `sections/query_in.h5ad`，使用自动表达层和网格宽度 4。三份模拟训练样本和一份单独生成的查询样本可比较 SpaAnno、Grid Ridge、Grid kNN、Grid ExtraTrees。输入由 `examples/make_labeled_sections.py` 生成，随机种子 4874。

## 文件和模拟设定

| 文件 | 维度 | 字段 |
| --- | --- | --- |
| `ref_in.h5ad` | 480 个参考细胞 × 216 个基因 | `obs.cell_type`，每类 80 个细胞 |
| `query_in.h5ad` | 1,675 个点位 × 215 个基因 | `obs.section` 为 Cortex，`obs.n_cells` 表示每点模拟细胞数，`obsm.spatial` 为二维物理位置 |

两份文件的 `X` 与 `layers["counts"]` 均存相同的非负整数计数。空间点位按三角晶格分布，相邻间距为一个任意长度单位。图像坐标从左上方开始，向右为 x 正方向，向下为 y 正方向。查询数据不含细胞类型或比例真值。

| 模拟参考类别 | 人工设定的高表达基因 |
| --- | --- |
| L2/3 IT | CUX2 |
| L4 IT | RORB |
| L5 IT | BCL11B |
| L6 CT | FOXP2 |
| Oligodendrocyte | PLP1、MBP |
| Astrocyte | GFAP |

其余 209 个模拟基因使用 DEMO 编号。脚本按照弯曲层带和局部富集设定各点位的混合比例。参考和查询分别独立抽取计数，点位之间允许存在自然的抽样波动。

## English quick start

This synthetic example contains no patient data. It illustrates the software workflow only. All marker preferences and spatial patterns were chosen for demonstration.

Load `ref_in.h5ad` (480 labelled cells, 216 genes) and `query_in.h5ad` (1,675 spots, 215 genes). Use the `counts` layer. To estimate fractions, use the reference cell labels in `cell_type`. The largest estimated fraction at a spot describes the dominant type and does not measure confidence. This example lacks independent annotated training sections.

For expression recovery, select a measured gene such as `CUX2` and specify `n_cells` to convert spot totals to per-cell values. Measured zeros remain observations. Try `MBP` separately in projection mode. Only the reference contains this gene, so no measured spatial values are available for local correction.

## 回放已导出的示例 · Replay a saved example

四个示例都使用合成输入和 CPU。进入含 `server.py` 的 `SpaAnno` 文件夹，先将其中一份 `demo/<name>/results.zip` 解压到新的可写目录。下面以 `enhance` 为例。只运行来自可信来源的脚本。

All four examples use synthetic inputs and the CPU. Run from the `SpaAnno` folder containing `server.py`. Extract one `demo/<name>/results.zip` to a new writable directory. The commands below use `enhance`. Only run scripts from trusted sources.

| 示例 · Name | 任务 · Task | 完整回放 · Full replay |
|---|---|---|
| `enhance` | 局部恢复 · Local recovery | SpaAnno + 4 个内置对照 · 4 built-in controls |
| `transfer` | 加用标注切片 · Annotated training sections | SpaAnno + 3 个内置对照 · 3 built-in controls |
| `annotate` | 参考细胞注释 · Reference cell labels | SpaAnno + 10 个对照，含可选 Python 和 R 环境 · 10 controls including optional Python and R tools |
| `whole` | 整基因预测 · Whole-gene prediction | SpaAnno + 6 个对照，含独立源码和 R 环境 · 6 controls including external source packages and R |

```text
python -m zipfile -e demo/enhance/results.zip example_enhance
```

仅复算 SpaAnno，使用基础环境 · SpaAnno alone in the base environment

```text
python -B example_enhance/rerun.txt
```

复算 SpaAnno 和全部原选对照 · SpaAnno and all originally selected controls

```text
python -B replay.py example_enhance
```

两种命令都检查输入与程序版本，并将新结果放入 `example_enhance/replay-*` 子目录。完整回放还校验对照程序。首次使用可先试 `enhance` 或 `transfer`。其他两组的完整回放需要按 [OPTIONAL.md](../OPTIONAL_CN.md) 安装依赖。若摘要不符，请使用与输出匹配的源码和输入，保留原始记录。

Both commands check the inputs and software version and create a fresh `example_enhance/replay-*` directory. Full replay also checks the control adapters. Start with `enhance` or `transfer` in the base environment. For full replay of the other examples, follow [OPTIONAL.md](../OPTIONAL_CN.md). If a digest differs, use the matching source and inputs and preserve the original records.

## 重新生成 · Regeneration

在含 SpaAnno 依赖的环境中进入示例目录，使用新的输出文件夹。Run this command from the demo directory in an environment with the SpaAnno dependencies. Seed 93054 is fixed in the script.

```text
python make_example.py --out-dir new_example
```
