# SpaAnno 本地图形工作台

[English](README.md) · [使用手册](GUIDE_CN.md) · [支持的格式](IMPORT_FORMATS_CN.md) · [可选方法](OPTIONAL_CN.md) · [命令行](CLI_CN.md) · [算法原理](METHODS_CN.md)

在浏览器中查看细胞类型比例和基因表达的空间分布。工作台连接本机 Python 服务，每种分析都附有可以直接查看的合成示例。

![工作台中的细胞组成空间分布](images/home_cn.png)

## 启动工作台

**从 Git 仓库运行。** 在仓库根目录安装 SpaAnno 后，运行 `python workbench.py` 即可。也可以用 `python workbench.py --export local/SpaAnno` 导出独立副本，再按下方说明运行。

**从独立源码运行。** 解压 `SpaAnno_Local.zip` 或进入导出的独立目录，确认 `server.py`、`pyproject.toml` 和 `src/` 位于同一目录。Windows 用户可在此处打开 PowerShell。

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install .
.\.venv\Scripts\python.exe server.py
```

完成首次安装后，Windows 用户可直接双击 `start.cmd`。macOS 和 Linux 用户可以运行下列命令。

```sh
python3.12 -m venv .venv
.venv/bin/python -m pip install .
.venv/bin/python server.py
```

右上角可切换语言。运行期间保留终端窗口，结束时按 Ctrl+C。默认将结果保存到 `~/SpaAnno/runs`，也可通过 `--workdir` 指定位置。请勿分享浏览器地址栏中的会话链接。

## 第一次分析

1. 打开[合成示例](demo/README_CN.md)，选择细胞类型或基因。
2. 选好任务，导入文件夹或压缩包。核对计数层、基因标识、组织、标签与坐标单位。需要时可在高级参数中手动调整。
3. 查看预检报告和预计耗时，运行后检查覆盖范围并导出结果。复算包可能含输入矩阵与样本标识。

## 已有其他方法的预测图

打开**校正预测图**，试跑示例。自己的数据可以按[四份输入表的格式](REFINE_CN.md)准备，无需重新训练原模型。

![浏览器中的局部残差校正](images/correction_cn.png)

[导入验证](IMPORT_CHECKS_CN.md) · [GitHub](https://github.com/GaoChuanjun-CompBio/SpaAnno) · [Zenodo](https://doi.org/10.5281/zenodo.25645708) · [MIT 许可](LICENSE)
