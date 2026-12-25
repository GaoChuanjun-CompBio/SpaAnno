# 安装与设备选择

[首页](README_CN.md) · [English](SETUP.md) · [命令行](CLI_CN.md) · [工作台](WORKBENCH_CN.md)

## 选择安装包

| 版本 | 运行位置 | 包含内容 |
|---|---|---|
| 代码仓库或源码 ZIP | 含 `workbench.py` 的目录 | Python 库、命令行、图形工作台、示例和测试 |
| `spaanno-1.0.0-py3-none-any.whl` | 任意工作目录 | Python 库、命令行及 `refine` 内置示例 |
| `SpaAnno_Local.zip` | 解压后含 `server.py` 的目录 | 独立工作台源码、计算模块和合成示例 |

使用 64 位 Python 3.11 或更高版本。以下示例采用 Python 3.12。首次安装依赖需要联网或准备好本地依赖包。

### Windows PowerShell

在源码根目录中运行以下命令。可以直接使用虚拟环境里的解释器，无需修改系统脚本策略。

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install .
.\.venv\Scripts\spaanno.exe doctor
.\.venv\Scripts\python.exe workbench.py
```

若使用独立工作台，将最后一行的 `workbench.py` 换成 `server.py`。要查看局部校正命令，可运行 `.\.venv\Scripts\spaanno.exe refine --help`。

### Linux 与 macOS

```sh
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install .
spaanno doctor
```

如果只需要 Python 库和命令行，可以激活新环境，在 wheel 所在目录运行 `python -m pip install ./spaanno-1.0.0-py3-none-any.whl`。安装后运行 `spaanno refine --example example_input` 即可生成示例 CSV。

## 选择计算设备

- **CPU**。默认安装即可使用。在 `annotate` 或 `enhance` 后添加 `--backend cpu` 可指定 CPU。
- **NVIDIA CUDA**。先安装与显卡驱动匹配的 CUDA 版 PyTorch，再安装 SpaAnno。可指定 `--backend cuda`，也可保留默认的 `auto`。
- **DirectML**。在支持 DirectML 的 Windows 电脑上，新建独立环境，运行 `python -m pip install ".[directml]"`。不要在同一环境混装多个 ONNX Runtime 版本。
- **自动识别**。SpaAnno 依次检查 CUDA、Windows DirectML 和 CPU。即使启用了显卡，部分步骤仍在 CPU 上运行。独立的 `refine` 命令使用 CPU。

跨设备复算时请记录实际设备、依赖版本、随机种子和线程数。[已测试的数值计算依赖](requirements/tested-py312.txt) 可作为 Python 3.12 的版本约束。若平台提供对应的安装包，可运行 `python -m pip install -c requirements/tested-py312.txt .`。若显卡要求其他版本的 PyTorch，请按 `pyproject.toml` 中的兼容范围安装。

<a id="troubleshooting"></a>
## 常见问题

| 现象 | 处理方法 |
|---|---|
| 找不到 `spaanno` 命令 | 激活安装 SpaAnno 的环境。也可以用 `python -m spaanno` 或 `python -m spaanno_refine` 调用相应模块。 |
| 找不到原始计数层 | 核对 `layers["counts"]` 和 `X`。若原始计数保存在 `X` 中，可按需指定 `--reference-layer X --query-layer X`。 |
| 找不到共有基因 | 核对物种、基因编号体系和重名基因。拟合前先做好标识符映射。 |
| 没有每个点位的实测细胞数 | 使用 `--projection-only` 做投影。只有输入已经按每细胞表示时才使用 `--per-cell`。 |
| 整张切片上都没有测目标基因 | 使用参考投影。局部校正需要同一切片上该基因的部分实测值。 |
| 输出位置已存在 | 换用新路径，保留此前结果方便对照。 |
| 工作台提示某项方法不可用 | 查看该方法的环境报告和[可选依赖说明](workbench/OPTIONAL_CN.md)。 |

需要反馈问题时，请附上[可复现问题的小型合成示例](CONTRIBUTING_CN.md)。
