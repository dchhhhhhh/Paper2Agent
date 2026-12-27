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

## 再用训练数据调整输出层

下面的[单模型改进命令](../../../paperflow/quality/traffic_refine.py)包含上文的训练和基线复算，空目录从头开始。已有此任务的单模型记录时自动复用。它使用[开发种子预先确定的正则化强度](readout/2026/fit.json) 0.01，在 3,023 个训练窗口的所有传感器上重拟合最后一层。原有权重和测试不变。不需要训练三份模型，也不要求运行开发阶段的选型实验。若从空目录开始，请至少预留 6 GB。

```powershell
python -B -X utf8 -m paperflow.quality.traffic_refine --base $base --out $out
Get-Content -Encoding utf8 "$out/refinement/verified.json"
```

加 `--fit-only` 会在完成原模型测试、冻结新输出层后暂停。去掉该参数再执行原命令，就能用新权重做全量预测。只有已完成的任务才能用 `--verify-only` 核对参数及重新计分。原始权重继续保存在单模型目录，独立拟合后的完整参数保存在 `refinement/model.pt`，可由该任务的 `Forecaster` 加载。原始数据、模型权重和完整预测只保存在运行电脑上。

## 从自动修复任务实际复跑

以 [traffic-reconnect 两轮检查与许可](../paths-v2/traffic/permit.json)作为起点，重新验证接口、训练和测试。最终实现与原开发任务相同，许可链不同。只用训练和验证选出的原模型在 3,413 个测试窗口、每窗口 96 步、每步 862 个传感器上得到 **MSE 0.4067090927440332**。重新从 CSV 构造的真值逐元素一致，复算差为 0。

与种子 2026 的原轨迹相比，10 轮训练及验证记录去掉耗时后完全相同。两个 PyTorch 文件的封装字节不同，解包核对的 28 个参数张量完全相同。两份完整预测的 SHA-256 相同，3,413 个逐窗口 MSE 最大差为 0。这里检验同一实现能否从不同的任务记录交付到同一结果。重新运行没有增加独立种子数。

[逐轮验证](../traffic-one/s2026-d256-late/validation.json) · [权重复核](../traffic-one/weights.json) · [测试复核](../traffic-one/test/verified.json) · [重放检查代码](single_replay.py)

在仓库根目录执行 `python -B -X utf8 -m evidence.accuracy.traffic.single_replay` 即可重算这些比较。完整权重和预测保存在训练电脑上，仓库保存两次的指纹、对比记录和逐窗口误差。

## 单条命令也可以重放最终的输出层调整

第二次对照由已修复任务的同一组权重继续。3,023 个训练窗口中共 2,605,826 条传感器记录参与拟合，按[提前固定的 0.01](https://github.com/dchhhhhhh/Paper2Agent/commit/7dbfe2e)重拟合输出层。验证 MSE 从 0.37777310 减至 0.37553522，测试 MSE 从 0.40670909 减至 **0.40445010**，相对下降 0.56%。按四个连续时间段分组，平均误差分别减少 0.000832、0.000481、0.002630 和 0.005095。全部 3,413 个窗口中有 2,075 个改善、1,338 个退步。

完整预测文件与开发种子原实验的指纹相同，逐窗口误差完全一致。从 CSV 重建测试真值后，独立计算与预测程序报告的差为 5.55 × 10⁻¹⁷。运行 `python -B -X utf8 -m evidence.accuracy.traffic.single_refit` 可核对训练统计量、冻结记录、全部预测指纹和各窗口的计分。

[拟合参数](../traffic-one/refinement/fit.json) · [预测摘要](../traffic-one/refinement/predictions.json) · [独立核验](../traffic-one/refinement/verified.json) · [复算脚本](single_refit.py)

## 这次复跑怎么解释

沿用第一次课程复现的种子 2026，10 轮、两层两头，宽度 256，前馈宽度 512，第 7 轮起每轮学习率减半，指数平均衰减率 0.99。每个训练窗口随机采样 172 个变量，验证与测试用全部 862 个变量。先按验证误差选轮，测试一组平均参数。可选的第二阶段只调整输出层。两个结果均为单模型预测，均未使用模型集成或验证集标签校准。结果只代表该 CPU 配置的重放。其他种子见[独立对照](README.md)。

[完整比较与两次独立种子确认](README.md) · [实际命令实现](../../../paperflow/quality/traffic_single.py) · [准入与恢复边界测试](../../../tests/test_traffic_single.py)
