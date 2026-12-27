# 从通过检查的任务直接训练一个宽度 256 的模型

完整研究共训练 9 条轨迹，包含开发比较和换种子确认。日常使用只需要一条。本入口读取先前用验证集选定的[固定配置](selection.json)，从已有的通过验证的代码开始，重新执行多宽度准入，训练一个模型并独立复算全部测试预测。

## 一次运行

在仓库根目录操作。准备[CPU 环境和 Traffic 材料](../../../README.md)。下面前两行创建一个本地复核任务并完成实现和检查。已经有状态为“可训练”或“已完成”的 iTransformer 任务时可直接使用相应路径。

```powershell
python -m paperflow new itransformer --name traffic-study
python -m paperflow run traffic-study
$base = '.paperflow/traffic-study'
$out = '../traffic-256'
python -B -X utf8 -m paperflow.quality.traffic_single --base $base --out $out --check-only
python -B -X utf8 -m paperflow.quality.traffic_single --base $base --out $out
```

`--check-only` 只跑准入，可省略。正式命令也会重查原任务的论文、材料、独立检查、修复和许可。宽度 32 的许可只用来确认来源。宽度 256 还须通过[另行审查的程序](../width/README.md)的 18 项检查、8 项行为与真实数据检查，以及两个输入的导数检查。任何必要证据不全，均不能启动训练。无需再次请求大模型。

单次运行与原有任务、完整研究使用不同目录。运行前预留至少 4.4 GB 可用空间。训练可持续数小时。中断后用相同命令和输出目录重新执行，从最后完整的轮次继续。任务源码、已固定的设置、材料或检查程序变化后，请另开一次任务。记录只写入指定目录。

## 交付与核对

| 文件 | 可以核对什么 |
| --- | --- |
| `single.json`、`admission.json`、`gate-256.json` | 原任务许可和源码指纹、扩展宽度、独立检查与导数证据 |
| `s2026-d256-late/validation.json`、`frozen.json` | 每轮覆盖量、验证误差、按验证误差选出的权重。最优的平均参数保存在同目录中 |
| `test/plan.json`、`test/verified.json` | 冻结的模型、原 CSV 重建真值的结果、预测点总数和独立复算误差 |
| `test/selected.npy`、`test/selected-by-window.npy` | 约 1.13 GB 的全量预测和每个时间起点的 MSE。评分时再次从本机数据读取真值 |

测试完成后可以只复算。该模式重新检查准入、验证分数、测试预测文件指纹和每个起点的误差，缺少测试文件时直接报告问题，不训练或补预测。

```powershell
python -B -X utf8 -m paperflow.quality.traffic_single --base $base --out $out --verify-only
Get-Content -Encoding utf8 "$out/test/verified.json"
```

## 这次复跑怎么解释

沿用第一次课程复现的种子 2026，10 轮、两层两头，宽度 256，前馈宽度 512，第 7 轮起每轮学习率减半，指数平均衰减率 0.99。按验证误差选轮。只测一组平均参数，单次前向，没有三模型集成、输出层再拟合或标签校准。训练每窗口随机采样 172 个变量，验证与测试用全部 862 个变量。结果只能作为该 CPU 配置的重放。新数据或新论文上的表现仍需另外验证。

[完整比较与两次独立种子确认](README.md) · [实际命令实现](../../../paperflow/quality/traffic_single.py) · [准入与恢复边界测试](../../../tests/test_traffic_single.py)
