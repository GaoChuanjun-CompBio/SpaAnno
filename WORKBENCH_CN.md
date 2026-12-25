# 本地图形工作台

[首页](README_CN.md) · [English](WORKBENCH.md) · [输入格式](workbench/IMPORT_FORMATS_CN.md) · [可选方法](workbench/OPTIONAL_CN.md)

先用合成切片熟悉界面。选择细胞类型或基因，查看它在组织中的分布，再导入自己的数据。

## 启动

按[安装说明](SETUP_CN.md)配置好环境，在仓库根目录运行以下命令。

```sh
python workbench.py
```

浏览器会打开本机地址 `127.0.0.1`。右上角可切换语言。保留终端窗口，使用结束后在终端按 Ctrl+C 退出。默认结果目录为 `~/SpaAnno/runs`，可用 `python workbench.py --workdir my_runs` 自行指定。

![合成组织切片的细胞类型组成](docs/assets/home_cn.png)

## 分析自己的数据

1. **选任务。** 选择细胞类型去卷积、整基因预测或局部表达恢复。如果已有预测结果，直接选择**校正预测图**。
2. **选文件夹或压缩包。** 支持 AnnData、10x H5 与 MTX、分隔符表格以及已完成细胞分割的部分 Xenium 数据。去卷积和表达重建还需带标签的参考数据。FASTQ、BAM 或未分割图像请先经过上游处理。
3. **检查预处理。** 核对物种、组织、基因编号、计数层、坐标单位与参考标签，查看保留点数和共有基因数。需要时在高级选项中调整字段与过滤条件。
4. **看空间分布。** 选中基因或细胞类型，在共同点位上比较方法。先确认覆盖范围和实际计算设备。没有评价参照时，空间图只用于比较预测分布。
5. **导出结果。** 保存表格、设置、引用和日志。复算包可能含表达矩阵与样本标识，分享前请核对数据使用许可。

## 直接校正其他映射方法的预测

![利用合成数据演示局部残差校正](docs/assets/correction_cn.png)

打开**校正预测图**，载入示例或提供点位坐标、非目标基因计数、原始预测和部分点位的实测表达量。[局部校正指南](REFINE_CN.md)说明了如何匹配点位和基因、表示缺测值、统一表达量单位。

## 导出独立工作台

需要长期配置外部方法时，可以把完整工作台导出到独立目录。导出的工作台与仓库使用相同的计算模块，可沿用当前 Python 环境。

```sh
python workbench.py --export local/SpaAnno
cd local/SpaAnno
python server.py
```

请在这个独立目录中运行 `replay.py` 和 `install_sources.py` 等工具。详见[使用手册](workbench/GUIDE_CN.md)、[导入验证](workbench/IMPORT_CHECKS_CN.md)和[可选方法说明](workbench/OPTIONAL_CN.md)。

## 可选对照方法

在代码仓库中使用 SpaGE 时，把可选包内的目录解压到仓库根目录的 `optional/SpaGE/`，保留许可与说明文件。对于[可选方法说明](workbench/OPTIONAL_CN.md)中列出的其他源码归档，先从原作者处下载，再在仓库根目录运行 `python workbench/install_sources.py METHOD archive.zip`。安装和启动默认都使用 `optional/sources/`，也可以统一设置环境变量 `SPAANNO_SOURCES`。安装后重启工作台。基础分析和内置示例均无需下载这些对照。
