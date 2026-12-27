# 同样的最后一层调整，能否改善原始学生

从[单学生命令](STUDENT.md)中的 A 开始。A 保留末轮权重和原始批归一化统计量。在最后四轮已降低学习率的条件下，[另一个实验](HEAD_RESULTS.md)只改平均并校准的 C，得到第 24 轮的 70.67%。本项在见过这些成绩后[登记](ADJUST.md)，检查仅在 C 上观察到的改善能否迁移到 A。**主要比较固定为第 48 轮只看原图**。两个终点共享训练前缀与同一个测试集，两个视图只表示推理次数不同。

标签调整沿用训练时的 50,000 张图，另存一份学生。每类 400 张计算方向，100 张选步幅。原学生曾见过整个训练集，步幅选择集只能用于训练内比较。方向和步幅都不读取测试分数。调整限定在最后一个线性层的权重和偏置，所有缓冲区及其他参数必须逐一保持不变。

## 第 24 轮的探索

训练内用于选择的 10,000 张图片上，七种步幅分别答对 8,075、8,141、8,173、8,091、7,604、6,412、4,813 张，选择 0.125。实际只改了 `fc.weight` 和 `fc.bias`。交叉熵梯度两种算法最大绝对差为 2.22 × 10⁻¹⁶。两个测试读取路径的原图和翻转图分数最大绝对差均为零。

| 同一批 10,000 张测试图 | 原始 A | 调整后 | 改对 | 改错 | 增减与 95% 区间，百分点 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 只看原图 | 71.16% | 72.14% | 264 | 166 | +0.98 [0.57, 1.38] |
| 原图与镜像各算一次 | 72.05% | 72.83% | 236 | 158 | +0.78 [0.41, 1.15] |

只看原图时有 52 个类别改善，11 个持平，37 个下降。两视图下分别为 45、20 和 35 个。对调整后的学生再加镜像，改对 228 张、改错 159 张，净多答对 69 张。这里仍然只训练了一条主干。

[调整前冻结](https://github.com/dchhhhhhh/Paper2Agent/commit/11d1480) · [测试前冻结](https://github.com/dchhhhhhh/Paper2Agent/commit/8ae8484) · [候选步幅](student-24-adjusted/plan.json) · [重新加载核对](student-24-adjusted/verified.json) · [逐类比较](student-24-adjusted/paired.json)

## 从自己的学生开始

下面两步只需要一条原始学生训练路线，不依赖恒定组、平均组或研究用对照结果。`$base` 指向已完成的单轮任务，`$out` 是相同的长训练输出目录。已有相同终点的原始学生时可直接跳过第一条。需要 48 轮时改动 `$n`。`fit` 只拟合并冻结分类层。`score` 在核对训练选择后用两种加载方式重放单图和翻转图，`verify` 检查此前存下的模型和预测。

```powershell
$n = 24
python -B -X utf8 -m paperflow.quality.dkd_student --base $base --out $out --endpoint $n --weights raw
python -B -X utf8 -m paperflow.quality.student_adjust --base $base --out $out --endpoint $n --action fit
python -B -X utf8 -m paperflow.quality.student_adjust --base $base --out $out --endpoint $n --action score
python -B -X utf8 -m paperflow.quality.student_adjust --base $base --out $out --endpoint $n --action verify
```

`student-24-adjusted/L.pt` 是调整后的单个学生。原始交付 `student-24-raw/A.pt` 保留。测试数字在各自目录的 `verified.json`。翻转时仍是此模型，原图和镜像各算一次，分类分数逐类等权平均。

## 只复查已发表的计分

在仓库根目录执行 `python -B -X utf8 -m evidence.accuracy.dkd.adjust_score --epoch 24`。加 `--official` 可以从原始标签重新抽取训练子集并逐图核对测试预测。与其他[配对比较](../PAIRS.md)相同，在每个真实类别内重采样 5,000 次，区间只反映图片构成的变化。
