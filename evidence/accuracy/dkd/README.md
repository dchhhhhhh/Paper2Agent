# DKD 在相同训练量下比较学习率和权重平均

如果目标是交付一个 CPU 学生模型，可以选择[20、24、48 轮](STUDENT.md)或[60 轮](SIXTY_STUDENT.md)。下面保留各次试验的比较和复算方法。

## 第 60 轮的原始学生单次为 74.53%

最后 12 轮逐步降低学习率，原始学生比同样训练到 60 轮、只在末 4 轮降学习率时多判对 74 张。用训练集调整分类层后单次达到 75.02%，翻转后再推理并合并两次预测为 75.51%。[查看预先指定的主比较、各项的逐图得失和基准设置](LENGTH_RESULTS.md)。

## 第 48 轮更准，主要收益依然来自末段学习率

用原始学生 A、每张图只预测一次，固定最后四轮线性降低学习率，将训练从 24 轮延长到 48 轮，Top-1 从 **71.16% 提高到 73.39%**。同样只训练 48 轮，最后四轮降低学习率比一直恒定高 **9.91 个百分点**。如果 CPU 时间有限，先在现有训练预算内留出末段降低学习率，再考虑增加轮数。

| 第 45 至 48 轮 | 原始学生 A | 重估批归一化 B | 平均后重估 C | C 加水平翻转 |
| --- | ---: | ---: | ---: | ---: |
| 学习率恒定为 0.05 | 63.48% | 64.60% | 69.85% | 70.03% |
| 从 0.05 逐步降低 | **73.39%** | 71.55% | 71.71% | 72.41% |
| 同一列的净变化，百分点 | +9.91 | +6.95 | +1.86 | +2.38 |

| 原始学生，原图单次推理 | 改对 | 改错 | 净增，百分点 | 分层配对 95% 区间 |
| --- | ---: | ---: | ---: | ---: |
| 末段降低，24 轮到 48 轮，预定主比较 | 570 | 347 | +2.23 | [1.66, 2.82] |
| 恒定，24 轮到 48 轮 | 1,171 | 867 | +3.04 | [2.21, 3.89] |
| 第 24 轮，恒定到末段降低 | 1,475 | 403 | +10.72 | [9.93, 11.51] |
| 第 48 轮，恒定到末段降低 | 1,353 | 362 | +9.91 | [9.15, 10.67] |

末段学习率的收益在这两个终点分别为 10.72 和 9.91 个百分点。用每张图片上四个判断共同计算，差值为 −0.81 个百分点，95% 区间为 [−1.81, 0.17]。区间包含零，目前证据不足以判断这项收益是否随训练时长下降。

第 48 轮线性组从 A 改到 B 损失 1.84 个百分点，从 B 改到 C 增加 0.16 个百分点。恒定组从 A 到 C 则增加 6.37 个百分点。对已降学习率的学生，应优先保留原始运行统计量。两条路线的 A、B、C 共六份原图分类分数均通过了逐项重放，最大绝对差为 0。

两条长程路线从第 24 轮恒定组继续到第 44 轮，再各自覆盖 4 × 50,000 张训练图片。两组首步更新、每轮顺序与增强输入、标签和结束时的随机状态逐项匹配。终点之间共用训练前缀，末四轮的图片排列不同。上述区间仅反映同一批测试图片的构成。48 轮是原作者 240 轮的五分之一，学习率也不同，不能直接作同设置的精度复现。

[事先登记](../HORIZON.md) · [共同断点](horizon/plateau/freeze.json) · [测试前冻结](https://github.com/dchhhhhhh/Paper2Agent/commit/d8166a1) · [恒定组](horizon/flat/test/verified.json) · [末段降低组](horizon/linear/test/verified.json) · [同轮次比较](horizon/paired.json) · [两个终点的逐图配对](horizon/comparison.json)

## 第 24 轮只改最后四轮的学习率

同一个第 20 轮断点出发，两组各做 3,128 次更新，第一步后学生、参数平均和动量完全一致。四轮的训练图片顺序、增强后输入、标签和最终随机数状态匹配。线性组在第二个更新后实际中断过一次，从保存的动量和随机数状态接续。每组均完整覆盖 4 × 50,000 张训练图片，教师始终冻结。

| 第 21 至 24 轮 | 原始学生 A | 重估批归一化 B | 平均后重估 C | C 加水平翻转 |
| --- | ---: | ---: | ---: | ---: |
| 学习率恒定为 0.05 | 60.44% | 62.75% | 67.97% | 68.76% |
| 从 0.05 逐步降低 | **71.16%** | 69.68% | 69.56% | 70.69% |
| 同一列的净变化，百分点 | +10.72 | +6.93 | +1.59 | +1.93 |

[预定的主对照](../BUDGET.md)看原始学生 A。线性组在 10,000 张官方测试图中改对 1,475 张、改错 403 张，净多对 1,072 张。按真实类别分层的 5,000 次配对重采样，差值的 95% 区间为 +9.93 至 +11.51 个百分点。100 个类别中有 78 个进步、6 个持平、16 个退步。两组所有 A、B、C 的原图分数在重新加载权重和图像后逐项相同。

**不能把各项收益直接相加。** 恒定组中 C 比 A 高 7.53 个百分点。换成下降安排后，C 反而比 A 低 1.60 个百分点。具体看，A 到 B 减少 1.48 个百分点，B 到 C 只再减 0.12 个百分点。差异主要出现在重估批归一化的步骤，把全部损失归因于参数平均会误导。表中原始学生只看原图，最右列只给 C 追加一次翻转推理。

这是单次训练的第 24 轮，相当于原作者 240 轮训练时长的十分之一。主比较的两条分支共享前 20 轮，只有一个训练种子。对照衡量这一训练状态下的策略差异，不能量化换种子后的不确定性。

[恒定组冻结](budget/flat/freeze.json) · [线性组冻结](budget/linear/freeze.json) · [测试前同时绑定两组方案](https://github.com/dchhhhhhh/Paper2Agent/commit/b178d81) · [恒定组实测](budget/flat/test/verified.json) · [线性组实测](budget/linear/test/verified.json) · [8 组逐图配对](budget/paired.json) · [分类层补充研究](HEAD_RESULTS.md)

## 第 20 轮完成预热

先看延长训练的效果。原始学生从[第 1 轮的 17.84%](../../p0_live/dkd/result.json)到第 5 轮的 43.78%，第 20 轮达到 56.34%。第 1 轮和第 20 轮相差 38.50 个百分点。这段时间蒸馏损失在训练目标中的权重也随预热增加。

在同一个[第 20 轮断点](at-20/freeze.json)上，原始学生的 Top-1 为 56.34%。重新估计批归一化统计量后是 60.23%，用平均参数再做相同处理后是 **66.56%**。三组都只看原图。相同的 10,000 张官方测试图片上，最后一组比原始学生净多认对 1,022 张。

| 变动 | 正确数 | Top-1 | 相对上一行改对 / 改错 | 相差多少个百分点 | 分层配对 95% 区间 |
| --- | ---: | ---: | ---: | ---: | ---: |
| A 原始学生 | 5,634 | 56.34% | — | — | — |
| B 用训练图片重估批归一化 | 6,023 | 60.23% | 767 / 378 | +3.89 | +3.23 至 +4.53 |
| C 换成平均参数，再做同样的重估 | 6,656 | 66.56% | 1,063 / 430 | +6.33 | +5.58 至 +7.02 |
| C 原图和水平翻转图的分数取平均 | 6,728 | 67.28% | 248 / 176 | +0.72 | +0.33 至 +1.12 |

[预先登记](../PROTOCOL.md)的主比较是 C 对 B。相同的 8,192 张训练图片用于重估统计量。按 100 类逐类比较，C 相对 B 提高 70 类、持平 6 类、下降 24 类。直接从 A 到 C，改对 1,502 张、改错 480 张，增益为 10.22 个百分点，区间为 +9.39 至 +11.01。翻转推理需要多一次前向计算，A 与 B 各自加翻转后为 57.19% 和 60.98%。表中区间只反映本次分层抽取图片的波动。

完成 15,640 次学生更新，其中 14,858 次同步更新指数平均副本。教师参数和统计量保持不变。训练命中率 64.74% 仅描述第 20 轮带增强、随训练变化的学生。按[作者的 240 轮配置](https://github.com/megvii-research/mdistiller/blob/master/configs/cifar100/dkd/res32x4_res8x4.yaml)，该轮仍处于[蒸馏预热](https://github.com/megvii-research/mdistiller/blob/master/mdistiller/engine/cfg.py#L152-L158)终点。单次 20 轮、校准和多视图结果都要与[基准论文表 7](https://arxiv.org/pdf/2505.20662#page=13)的 74.56% 分开标注。

[原图预测与逐项重算](at-20/test/verified.json) · [翻转重算](at-20/flip/verified.json) · [逐类配对表](at-20/paired.json) · [原始断点与任务](study.json) · [训练结束记录](finished.json)

## 第 5 轮中间检查

对[已冻结的第 5 轮](at-05/freeze.json)重新估计批归一化统计量，再比较训练末尾的普通参数与指数移动平均参数。三组来自同一份运行。使用全部 10,000 张测试图片，按第一预测类别计分。独立读取官方测试文件和重新加载权重后，三组逐项分类分数的最大绝对差均为 0。见[测试设定](at-05/test/plan.json)和[独立复核记录](at-05/test/verified.json)。

| 使用的学生模型 | 第一预测正确数 | Top-1 | 对照 | 改对 | 改错 | 净变化 |
| --- | ---: | ---: | --- | ---: | ---: | ---: |
| A 原始学生 | 4,378 | 43.78% | — | — | — | — |
| B 原始参数，重新估计批归一化 | 4,866 | 48.66% | 相对 A | 1,001 | 513 | +4.88 个百分点 |
| C 平均参数，同样重新估计批归一化 | 5,367 | 53.67% | 相对 B | 1,073 | 572 | +5.01 个百分点 |

直接对应同一张图，C 相对 A 改对 1,623 张、改错 634 张，净增 989 张。普通参数训练仍按原来方式继续，平均参数只在旁路更新。这个对照没有改变训练步数、教师或蒸馏公式。第 5 轮蒸馏权重才达到预热目标的四分之一，主终点固定在第 20 轮。

**额外一次翻转推理。** 同一权重下，原图与水平翻转图的分类分数先取平均再选类别，A、B、C 分别达到 44.26%、49.38%、54.32%。C 相比单视图改对 204 张、改错 139 张，净增 0.65 个百分点。这里增加了一次前向计算。见[翻转重放](at-05/flip/verified.json)。

**哪些类别改善了。** C 相比 B，在 100 个类别中有 64 类准确率提高，3 类持平，33 类下降。按每类 100 张图片分层配对重采样 5,000 次，差值中间 95% 为 +4.25 至 +5.74 个百分点。C 增加翻转后的对应区间为 +0.29 至 +1.01 个百分点。该分析只衡量样本组成的影响，不能说明换训练种子能否保持提升。见[六项完整配对记录](at-05/paired.json)。

## 从冻结权重得到成绩

如果已有下文训练生成的第 5 轮冻结记录，可在仓库根目录运行。第 20 轮结束时把 `$epoch` 设为 20，依次重复三条计分命令。

```powershell
$epoch = 5
$base = '.paperflow/student'
$dest = '../long-student'
python -m paperflow.quality.dkd_eval --base $base --out $dest --epoch $epoch
python -m paperflow.quality.dkd_flip --base $base --out $dest --epoch $epoch
python -m evidence.accuracy.dkd.score --base $base --root $dest --official --write --epoch $epoch
```

第一条在读取测试集前固定 A 原始学生、B 重新校准批归一化的原始学生和 C 同样校准的指数平均学生。每个模型用两套处理代码读取分类图片，逐张重放分类分数。第二条测[翻转推理](../INFERENCE.md)。第三条重新核对本机原始标签和预测，再生成[按类别配对分析](../PAIRS.md)。它不会输出测试图片或标签。

在仅有 Git 存档的环境里，用 `python -m evidence.accuracy.dkd.score` 复算第 5 和第 20 轮的命中数、改对和改错的计数与重采样区间。再加 `--official` 使用本机的官方文件核对每张图片。

[预先登记的三组对照](../PROTOCOL.md)从通过 Paperflow 验证的单轮任务继续。使用相同的 DKD 损失、冻结的教师、相同的学生参数、SGD 动量和逐批增强顺序。EMA 是独立的学生参数副本，第一轮已结束时才开始平均，不会反馈给训练。长程任务与原任务使用不同目录。

## 从完成的单轮任务继续

在仓库根目录使用同一 Python 环境。先按[工作台说明](../../../paperflow/README.md)准备数据，运行 `python -m paperflow new dkd --name student` 和 `python -m paperflow run student --train`，或直接指定已有的相应单轮任务目录。运行以下两条命令会在第 784 次更新暂停，再从该位置继续到第 20 轮。省略首次的暂停选项即可连续运行。需要数小时 CPU 时间。

```powershell
python -m paperflow.quality.dkd_run --base .paperflow/student --out ../long-student --pause-after 784
python -m paperflow.quality.dkd_run --base .paperflow/student --out ../long-student --resume
```

`study.json` 记录来源和实验范围，`progress.json` 指向最近一次完整保存的模型、优化器、参数平均和随机数状态。写入途中被打断时仍可使用前一次保存。每 32 次更新记录进度，每轮另存一条记录。第 5 和第 20 轮分别冻结原始和平均参数，训练程序不调用测试计分。

## 恢复有无改变训练

[第 800 次更新核对](continuity.json)使用两个独立目录。第一组由原来的 `dkd_cpu.train` 从第 782 次直接训练到第 800 次。第二组打开参数平均，第 784 次暂停，恢复后继续。两组都使用第 2 轮开头相同的 1,152 张训练图片。用 `torch.equal` 逐一核对，学生的 62 个参数和缓冲区张量、32 份优化器动量和随机数状态相同。累计损失和训练命中数也相同。该对照只检验这 18 步的连续性。

## 独立追加四轮的配对比较

第 20 轮结束且已完成该轮的三组测试后，可以用[预先登记的两种学习率](../BUDGET.md)各自从相同断点继续训练。需要第 20 轮的恢复文件，只有权重的压缩包缺少动量和随机数状态。以下代码接上文的 `$base` 和 `$dest`。两组训练在各自子目录保存进度。要验证中断恢复，可在任一组初次运行时添加 `--pause-after 2`，再对该组去掉暂停选项并使用 `--resume`。

```powershell
python -m paperflow.quality.budget_run --base $base --out $dest --arm flat
python -m paperflow.quality.budget_run --base $base --out $dest --arm linear
python -m evidence.accuracy.dkd.budget --base $base --root $dest --stage train
python -m paperflow.quality.budget_eval --base $base --out $dest --plan-only
python -m evidence.accuracy.dkd.budget --base $base --root $dest --stage plan
python -m paperflow.quality.budget_eval --base $base --out $dest
python -m evidence.accuracy.dkd.budget --base $base --root $dest --official --write
```

前三条只训练、核对共同起点与每轮输入，随后两条在读取补充实验测试结果前固定两组的三种权重和校准方式。最后两条执行测试并按图片配对。Git 记录齐备时，`python -m evidence.accuracy.dkd.budget` 可使用已发布的计数复算，加入 `--official` 从本机原始标签重建。

## 在同一训练轨迹上延长至第 48 轮

[双时长方案](../HORIZON.md)用完全相同的程序比较两个训练预算。第 24 轮恒定组保留完整的学生、参数平均、优化器与随机数状态。从这里追加 20 轮，再分别运行两个四轮末段。第 44 轮只允许保存断点，不能进入评测。没有开启 GPU。接上文命令执行，若某个训练子目录已有断点，只在对应的 `budget_run` 命令后添加 `--resume`。

```powershell
python -m paperflow.quality.budget_run --base $base --out $dest --endpoint 44 --arm plateau
python -m evidence.accuracy.dkd.budget --base $base --root $dest --endpoint 44 --stage train
python -m paperflow.quality.budget_run --base $base --out $dest --endpoint 48 --arm flat
python -m paperflow.quality.budget_run --base $base --out $dest --endpoint 48 --arm linear
python -m evidence.accuracy.dkd.budget --base $base --root $dest --endpoint 48 --stage train
python -m paperflow.quality.budget_eval --base $base --out $dest --endpoint 48 --plan-only
python -m evidence.accuracy.dkd.budget --base $base --root $dest --endpoint 48 --stage plan
python -m paperflow.quality.budget_eval --base $base --out $dest --endpoint 48
python -m evidence.accuracy.dkd.budget --base $base --root $dest --endpoint 48 --official --write
python -m evidence.accuracy.dkd.horizon --base $base --root $dest --official --write
```

最后一条命令对同一张图记录四个判断，依次为第 24 轮恒定、线性和第 48 轮恒定、线性。按真实类别汇总成 100 行，每行 16 种对错组合。以 1 表示分类正确、0 表示错误，逐图计算“第 48 轮线性减恒定”与“第 24 轮线性减恒定”之间的差。一次重采样保留同一张图片上的四个判断，再按类分层计算区间。这样能直接检查末段降学习率的效果是否随训练时长改变。已有完整 Git 记录时，用 `python -m evidence.accuracy.dkd.horizon` 重算，加入 `--official` 时再读取本机的真实标签。
