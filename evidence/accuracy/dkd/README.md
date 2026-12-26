# DKD 在同一训练轨迹上比较权重平均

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
