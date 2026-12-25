*[English Optional Controls (OPTIONAL.md)](OPTIONAL.md)*

**从 Git 仓库启动时**，可选 SpaGE 包应放在仓库根目录的 `optional/SpaGE/`。下表中的源码归档可在仓库根目录运行 `python workbench/install_sources.py METHOD archive.zip` 安装。下文以独立工作台 `SpaAnno_Local.zip` 的目录结构为例。

# 可选方法与复算环境 | Optional controls

你可以不安装任何第三方对照，直接使用 SpaAnno 和随附的本地基线。工作台不会代你下载、更新或重新授权其他项目。启动器针对当前计算机查找已经配置好的环境。移动到其他设备时，请按需准备下面的组件。安装后重启本地工作台。

The base application runs on its own. External projects and runtimes are installed separately. Each selected control runs in a new local CPU process. The device selector applies to SpaAnno only. The desktop app never downloads packages or source files. Restart the server after changing environments.

## 导入文件时的可选依赖

- 常规 AnnData、10x H5、MTX、CSV、TSV 和支持的压缩包使用基础环境。Parquet 位置表需在同一 Python 环境执行 `python -m pip install pyarrow`。Windows 本地整包已含 PyArrow。
- 可信的 RDS 文件才应启用读取。在本机安装 R，确保 `Rscript` 可从启动终端找到。裸计数矩阵使用 Matrix。Seurat 对象需要 SeuratObject，带图像的空间对象还需要 Seurat。SingleCellExperiment、SpatialExperiment、SummarizedExperiment 各需相应的包。RDS 适配不会自动安装它们。可将同一对象导出为 H5AD 或矩阵加 CSV 后再导入。
- 对 Seurat 使用原始 RNA、Spatial 或相应测量 assay。若有多层分批计数，需先核实每一层的细胞和特征，再明确导出一个原始矩阵。SCT 和 integrated 不作为原始计数输入。
- 本机 Windows 启动器使用随包运行环境。若从别处移动工具，用户可以通过 `SPAANNO_PYTHON` 指定独立 Python，`SPAANNO_WORK` 仅是本机已有扩展环境的可选入口。公开源码版无项目路径依赖。

For Parquet coordinates install `pyarrow` in the workbench environment. RDS requires a trusted file, Rscript, Matrix and packages for the respective object. Seurat image coordinates also require Seurat. Keep the original assay and export a single unambiguous counts layer. No R installation is needed for AnnData, MEX or plain count tables.

## 选择方法

| 实验 | 可用的本地基线 | 另装的对照 |
|---|---|---|
| 仅用细胞类型标签估计比例 | NNLS、Ridge、KNN15 | Cell2location、DestVI、Tangram、STdGCN、Seurat、RCTD、dtangle |
| 另有带标注训练切片 | Grid Ridge、Grid kNN、Grid ExtraTrees | 无 |
| 已测基因的局部表达恢复 | Spatial kNN、Expression kNN、Ridge (local)、Ridge tuned | 无 |
| 整基因预测 | SpaAnno 独立可用 | SpaGE、SpaGE + SPRITE、ENVI、SpaIM、Seurat、Tangram |

每组都包含 SpaAnno。未安装或版本不匹配的对照在选择窗口中列明原因。软件先检查安装与输入条件，实际拟合时仍可能遇到数据或运行环境不兼容。失败项单独保存日志，其他方法继续计算。工作台不会用另一种算法替代失败项。包含单个方法失败的结果包请先检查 `comparison_status.json`。

## Python 与 R

- 主程序建议 Python 3.12。在工作台目录按 [使用说明](GUIDE_CN.md) 安装。辅助计算用到主程序依赖。方法目录记录各方法来源、适用输入和引用。
- `SPAANNO_METHODS` 指向另一个 Python 解释器的完整路径，用于 Tangram、DestVI、Cell2location、STdGCN、SpaIM 和 SpaGE + SPRITE。`SPAANNO_ENVI` 可单独指定运行 ENVI 的解释器。未指定时检查主解释器。不要把目录名当解释器路径。对照环境也需要 NumPy、SciPy、AnnData、h5py、pandas 和 scikit-learn。
- 本机验证过的直接依赖版本见 [环境清单](tested_packages.json)。Cell2location 0.1.5、scvi-tools 1.4.0.post1、pyro-ppl 1.9.1 和 tangram-sc 1.0.4 有明确版本检查。ENVI 使用 JAX CPU。清单记录实际测试环境，跨平台安装还需按操作系统和解释器选择兼容构建。
- 独立安装 R 并让 `Rscript` 可在 PATH 中找到。需要 Matrix、jsonlite，以及所选的 Seurat 5.4.0、spacexr 2.2.1 或 dtangle 2.0.10。Windows 可在启动前通过 `R_LIBS_USER` 指定库目录。R 进程按文件传入矩阵和编码后的标签，按点位及类别重新对齐。R 包没有并入此安装包。
- SpaGE 使用单独的可选包。将 `SpaGE_Optional.zip` 解压到与 SpaAnno 文件夹相同的父目录，使 `optional/SpaGE/main.py` 和 `SpaAnno/server.py` 同时存在。保留随包 LICENSE 与 README.txt。SpaGE + SPRITE 使用下表 SPRITE 存档中自带的 SpaGE 代码。

Set `SPAANNO_METHODS` and `SPAANNO_ENVI` to absolute paths to installed Python executables, and add Rscript to PATH. The default is the main interpreter. External environments require the shared numerical packages listed above. See [tested_packages.json](tested_packages.json) for versions observed on Windows. The list is an inventory, not a cross-platform installation lock. For the separate SpaGE archive, keep optional/SpaGE and SpaAnno under the same parent.

## 经校验的作者存档

| 方法 | 手动下载的版本 | 安装参数 | 工作台的适配 |
|---|---|---|---|
| STdGCN | [Yawei Li 与 Luo Lab at Northwestern University，Zenodo 12775443](https://zenodo.org/records/12775443)，`luoyuanlab/stdgcn-v1.0.0.zip` | `STdGCN` | CPU、稀疏图、流式生成伪点位、进度记录及抽样核对 |
| SpaIM | [Bo Li，Zenodo 16684835](https://zenodo.org/records/16684835)，仅 `SpaIM_Code.zip` | `SpaIM` | 复用网络结构，训练和张量操作适配 CPU，保留原生输出和按参考均值换算的估计 |
| ENVI | [dpeerlab/ENVI 138464fa177f](https://codeload.github.com/dpeerlab/ENVI/zip/138464fa177f) | `ENVI` | 按切片处理，记录 16,000 步训练的进度 |
| SpaGE + SPRITE | [sunericd/SPRITE af5375a37d2d](https://codeload.github.com/sunericd/SPRITE/zip/af5375a37d2d) | `SPRITE` | 使用共用面板，运行所需增强函数，跳过未调用的 Squidpy 建图依赖 |

前两份指定归档标注为 [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)。后两份源文件按各自归档中的 MIT 文本使用。保留原作者、出处、许可证和适配说明。此处仅指明所用代码存档，不包括其他版本、模型或数据。引用详情见 `catalog.json` 和每次运行的 `citations.txt`。请按各项目自身的许可要求使用。

下载后在工作台目录执行下面的命令，路径请换为你保存的文件名。它只读取本地文件。将第四个示例中的 SPRITE 替换为其他安装参数时，同时更换对应的压缩包。

```powershell
python install_sources.py STdGCN "stdgcn-v1.0.0.zip"
python install_sources.py SpaIM "SpaIM_Code.zip"
python install_sources.py ENVI "ENVI.zip"
python install_sources.py SPRITE "SPRITE.zip"
```

默认安装到与 SpaAnno 并列的 `optional/sources` 目录，可通过 `SPAANNO_SOURCES` 指定其他路径。安装程序核对 [verified_sources.json](verified_sources.json) 中的存档与文件 SHA-256，只写入必要源码和说明文件，不覆盖已有目录。若下载站重新打包导致哈希变化，请核实来源和文件后重新评估，勿停用校验。

使用 `python install_sources.py METHOD archive.zip` 安装本地存档。程序核对存档及各源码文件的校验值，保留署名文件并避免覆盖已有安装。若需更改路径，请在安装和启动前设置 `SPAANNO_SOURCES`。上表中的 STdGCN 与 SpaIM 许可仅适用于列出的存档。

## 结果与限制

- 正常运行后，检查 `timing.json`、`methods.json`、`citations.txt` 和 `provenance.json`。每项对照目录中的 `run.json` 或日志记录具体参数、版本、设备和数据处理。对照进程请求单线程数值库，某些后端仍可能在编译或调度中使用其他线程。
- 同片比较要求点位、切片、坐标、目标、单位一致。局部恢复还校验折号。Seurat 标签转移分数及不同去卷积模型的归一化输出代表相对组成估计，不等同于经实验校准的概率。表达方法的显示值换算到相同单位，解释时仍要注意方法的尺度假设。
- 本工作台的 CPU 适配、参考子集、预处理和资源配置，以实际导出的记录为准。界面示例全部是模拟输入，用来检查操作与格式，不能用于推断论文结论或方法排名。
- 可在同一工作台及相同环境里运行 `python -B replay.py "解压后的结果目录"`，核对输入、主程序和各对照适配文件的摘要，并在新目录中重复计算。保留原始输入与环境记录。自动选择设备可能导致异机数值不同。
