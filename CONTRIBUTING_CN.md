# 参与 SpaAnno

[首页](README_CN.md) · [English](CONTRIBUTING.md)

## 反馈问题

请在 [GitHub Issues](https://github.com/GaoChuanjun-CompBio/SpaAnno/issues) 中说明 SpaAnno 版本、操作系统、Python 版本、运行命令或界面操作、预期结果和实际结果。优先用少量合成数据重现问题。请隐去个人路径和样本编号，不要提交患者数据、账号凭据或工作台会话地址。

## 验证改动

在新环境中以可编辑模式安装，根据改动范围运行相应测试。

```sh
python -m pip install -e .
python -m unittest discover -s tests -v
python workbench.py --export local/SpaAnno
cd local/SpaAnno
python -m unittest discover -s tests -v
```

再次测试工作台时请导出到新的目录。若命令行或文件行为有变化，请运行[首页示例](README_CN.md)并同步更新中英文说明。

## 提交改动

说明使用场景、改动内容和验证方法。涉及数值计算时，请说明单位、缺测处理、对照数据、计算设备和误差容限。将算法变化和格式调整分开提交。请确认有权按[项目许可](LICENSE)分享所提交的材料。
