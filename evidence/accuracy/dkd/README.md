# DKD 在同一训练轨迹上比较权重平均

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

在仅有 Git 存档的环境里，用 `python -m evidence.accuracy.dkd.score --epoch 5` 对已发布的第 5 轮记录复算命中数、改对和改错的计数与重采样区间。再加 `--official` 才会用本机的官方文件核对每张图片。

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
