# Traffic-96 的 CPU 对照

只想把已选配置用到自己通过检查的任务时，按[单模型运行说明](SINGLE.md)执行一条 CPU 训练命令。完整对照还包括其他模型和独立确认种子。

使用[原任务通过检查的生成代码](../../p0_live/itransformer/r1.py)。相同的历史长度、预测长度、数据划分、172 个训练变量、全部 862 个评估变量、两头和两层。[主比较](../PROTOCOL.md)按验证 MSE 选权重。验证集覆盖 1,661 个窗口。最终测试才使用全部 3,413 个窗口，按训练段均值和标准差标准化。每个窗口包含 96 × 862 项，重叠时间不能当作独立样本。

## 开发阶段

| 宽度与学习率 | 普通参数的最低验证 MSE | 参数平均的最低验证 MSE | 证据 |
| --- | ---: | ---: | --- |
| 32，恒定 | 0.436926 | 0.433649 | [每轮记录](s2026-d32-constant/validation.json) |
| 32，第 7 轮起每轮减半 | 0.439337 | 0.439189 | [每轮记录](s2026-d32-late/validation.json) |
| 128，恒定 | 0.395489 | 0.389557 | [每轮记录](s2026-d128-constant/validation.json) |
| 128，第 7 轮起每轮减半 | 0.392268 | 0.392421 | [每轮记录](s2026-d128-late/validation.json) |
| 256，第 7 轮起每轮减半 | 0.378019 | **0.377773** | [每轮记录](s2026-d256-late/validation.json) |

五条轨迹的两套权重均在第 10 轮取得各自最低的验证 MSE。[冻结的选择](selection.json)是宽度 256、前馈宽度 512、第 7 轮起每轮将学习率减半、指数平均衰减率 0.99。相对宽度 32 的普通参数和恒定学习率，验证误差下降 13.54%。此数不能用于与文献测试集对标。

保持第 7 轮起减半的安排，宽度从 128 加到 256 后，普通参数的验证误差从 0.392268 降至 0.378019。在 256 的同一条轨迹上，改用指数平均仅再降低 0.000246。增大容量和参数平均的贡献在不同宽度下有差异。没有宽度 256 恒定学习率这一格，不能单独估计减半对 256 的作用。

在同一开发种子 2026、相同恒定学习率下，宽度由 32 增至 128 时，前馈宽度也从 64 增至 256。普通参数最低验证 MSE 降低 9.48%，两边都使用参数平均时降低 10.17%。这些变化尚未扣除开发选型影响。评判依据为固定配置后的独立种子和时间段。

两种宽度分别核对了开始降低学习率之前的 6 轮。相同宽度下，两种安排的训练 MSE 和两套验证 MSE 均逐轮完全相同。第 7 轮起降低学习率的效果因配置而异。宽度 128 使用普通参数时，验证 MSE 从 0.395489 降到 0.392268。使用平均参数时却从 0.389557 升至 0.392421。宽度 32 的两套参数都没有从后期减半中受益。

## 固定配置后换两个种子

在开发选型提交 `195eead` 之后，分别从头训练两组。训练时各自保留普通参数与移动平均。本表始终用基线的普通参数、所选配置的移动平均，没有按确认结果改选。四个最低验证误差均出现在第 10 轮，四次训练均逐轮检查 12,089 个训练窗口和 1,661 个验证窗口，权重指纹一致。

| 确认种子 | 宽度 32 普通参数 | 宽度 256 参数平均 | 验证 MSE 降幅 |
| --- | ---: | ---: | ---: |
| 2027 | [0.440804](s2027-d32-constant/validation.json) | [0.372045](s2027-d256-late/validation.json) | 15.60% |
| 2028 | [0.436634](s2028-d32-constant/validation.json) | [0.373842](s2028-d256-late/validation.json) | 14.38% |
| 两个单模型分数均值 | 0.438719 | 0.372944 | 14.99% |

最后一行先平均两组各自的 MSE，再计算相对降幅。对多个模型的预测先求平均属于另一项集成实验。两个确认种子共用相同验证时间段，只改变初始化和训练随机性。泛化到后一个时间段要看测试分数。

## 如何重做

安装[仓库依赖并准备原材料](../../../README.md)。从一个已有训练许可且完成训练和复算的 Traffic 窄模型任务开始。示例任务名为 `traffic-study`。在仓库根目录用 PowerShell 运行。每条轨迹需要较长 CPU 时间，完整预测仅留在本机。单个测试数组约 1.13 GB。请为多模型测试预留存储空间。所有步骤的输出位置与原任务分开。

```powershell
$base = '.paperflow/traffic-study'
$dest = '../study/traffic'
python -m paperflow.quality.traffic_run --base $base --out $dest --group dev
python -m evidence.accuracy.traffic.score --base $base --root $dest --selection-only
python -m paperflow.quality.traffic_run --base $base --out $dest --group confirm
```

开发先跑五种配置，每个模型同时记录两套参数。选出唯一优胜方案后，确认组分别以 2027、2028 为种子重新训练基线和优胜方案，两边仍各按验证选轮。已完成轨迹核验后会跳过。若中断，原命令可从完整轮次恢复。[多宽度安全检查](../width/README.md)不通过时应回看代码与证据。

补充研究包括[用训练目标重新拟合输出层](../READOUT.md)与[拟合验证集残差](../INFERENCE.md)。它们不改变主实验权重。重做完整实验时，先冻结三种子的所有额外参数，才进入测试。只重做主实验可以略过本段，并仅执行下段前三条计分命令。

```powershell
python -m paperflow.quality.readout_fit --base $base --out $dest --group dev
python -m paperflow.quality.readout_fit --base $base --out $dest --group confirm
python -m paperflow.quality.forecast_calibration --base $base --out $dest
```

三个测试入口各自核对检查点、验证成绩、时间窗口和原始 CSV 真值，并把保存的预测重新算一遍。最后两组命令分别生成补充计分和配对报告。

```powershell
python -m paperflow.quality.traffic_eval --base $base --out $dest --seed 2026
python -m paperflow.quality.traffic_eval --base $base --out $dest --seed 2027
python -m paperflow.quality.traffic_eval --base $base --out $dest --seed 2028
python -m paperflow.quality.forecast_ensemble --base $base --out $dest
python -m evidence.accuracy.traffic.score --base $base --root $dest --write
python -m paperflow.quality.readout_eval --base $base --out $dest
python -m evidence.accuracy.traffic.readout --base $base --root $dest --write
```

[计分复核程序](score.py)默认读取 Git 中的轻量研究记录。用 `--base` 指明自己已经完成的原任务，`--root` 指向该任务的扩展实验目录。复核前会重新审核训练许可、模型、配置和测试证据是否匹配。完整复现需原数据和本机预测。仅有汇总曲线可以复算选轮、报告差值与统计分解，无法重建每个传感器的预测。
