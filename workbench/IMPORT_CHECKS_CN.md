*[English Import Checks (IMPORT_CHECKS.md)](IMPORT_CHECKS.md)*

# 文件夹导入验收记录

2026-12-19 · Windows x64 · Python 3.12

## 本地数据检查

下列 7 份空间输入共完成 9 次有效运行，涉及 6 组数据。两张淋巴结切片属于同一项研究。同一份输入完成多项任务时分别列出。这里记录文件读取、质控和推理能否完成，不提供算法性能排名或独立生物学验证。真实输入及其预测不在软件发布包内。

| 数据 | 输入形式 | 任务 | 参考细胞 | 空间输入行 | 输出点或网格 | 类型或基因数 |
|---|---|---|---:|---:|---:|---:|
| 10x IDC 乳腺癌 | 10x H5 + spatial.tar.gz | 注释 | 19311 | 4727 | 4727 | 9 |
| GSE245110 小鼠淋巴结 1 | MTX + TSV.GZ + 位置表 | 注释 | 13964 | 4992 | 885 | 22 |
| GSE245110 小鼠淋巴结 2 | MTX + TSV.GZ + 位置表 | 注释 | 13964 | 657 | 657 | 22 |
| 成年小鼠脑前部 | H5AD counts 层 | 注释 | 14249 | 2695 | 2695 | 22 |
| Spotiphy 小鼠脑 | Seurat Spatial RDS | 注释 | 7175 | 3476 | 3476 | 10 |
| Lohoff 小鼠胚胎 | 成对 H5AD | 注释 | 34342 | 1462 | 1462 | 24 |
| Lohoff 小鼠胚胎 | 成对 H5AD | 整基因预测 | 34342 | 1462 | 1462 | 4 |
| GSE334656 小鼠肾 | Xenium H5 + 细胞表 + 旧 H5AD | 网格注释 | 1833 | 155086 | 2185 | 10 |
| GSE334656 小鼠肾 | Xenium H5 + 细胞表 + 旧 H5AD | 局部恢复 | 1833 | 155086 | 2185 | 4 |

- 每项都完成实际 CPU 推理。检查了输出 ID 唯一性、行数、坐标数量、数值有限性与非负性，并核对注释结果逐行合计为 1。修改识别规则后重新读取源文件，对照运行时标准化矩阵，核对计数、行列 ID、保留的观测字段、坐标和模型配置。
- 两张淋巴结切片分别与另一份已整理的输入按点位和基因 ID 对齐。各自在 15,604 个共有基因上的计数逐元素一致。第一张位置表保留 885 个组织内条码。
- 小鼠肾使用对应物种的肾脏参考，明确指定早期 AnnData 的 `raw.X`。排除 16 个基因表达通道零计数的细胞后，155,070 个细胞按边长 100 聚为 2,185 个有效网格，逐格核对了成员数。先前误配物种的试跑未计入。相同误配输入在新流程中会在拟合前被要求核实。
- RDS 读入使用本机 R 和 Seurat，已核实参考与查询均来自小鼠后再确认大小写差异。Lohoff 与小鼠脑 H5AD 使用现有整理过的文件。测试涵盖原始计数文件与已整理对象，不包含从 FASTQ 开始的上游计算。

## 可公开复查的测试

```shell
python -B -m unittest discover -s tests -v
```

随包的 29 项导入检查使用人工构造或随附示例。带 PyArrow 的本机环境全部通过，基础环境跳过 1 项 Parquet 测试。用文件夹入口导入示例 ZIP，按原有 CPU 配置分别复算仅参考注释、带标注切片的注释、整基因预测和局部表达恢复，四项与对应示例的最大绝对差均为 0，行列标识一致。本结论限于相同设置和本次环境。

浏览器实测覆盖文件夹与压缩包、历史参考复用、主动调整质控、预检失败后返回、运行与取消、前后台进度、多方法比较和导出。另用 Lohoff 输入走通了选择目录、检查并分析、打开报告和下载结果的完整流程。界面布局在 355、414、768、1080、1440 像素宽度下检查。

## Scope of the checks

Seven real spatial inputs from six dataset groups were used for nine completed CPU runs. Two samples came from the same lymph node study. Model inputs were re-imported and compared with the processed inputs used for inference. The 29 bundled import tests run with synthetic data. Parquet requires the optional PyArrow dependency. The four bundled CPU examples reproduced the reference predictions with zero maximum absolute difference in this environment. These are software checks and do not establish prediction accuracy, cross-hardware equivalence or external validation.
