# 只调分类层，DKD 学生还会分得更准吗

[比较方案](HEAD.md)在读取第 24 和 48 轮的分类成绩前固定。A、B、C 的原始对比仍见[训练报告](README.md)。这里以 C 为共同起点，三组都只看原图，区别只有最后一层的权重和偏置。每个时长各自在 40,000 张训练图片上算更新方向，在另外 10,000 张训练图上确定步幅。原始学生以前见过这些训练图片。步幅锁定后才给这次调整后的模型计算测试成绩。

## 第 20 轮用于开发检查

在同一批 10,000 张 CIFAR-100 官方测试图片上，直接使用 C 答对 6,656 张。仅用标签调整后多答对 115 张，蒸馏目标调整后多答对 102 张。两者的直接差为 −0.13 个百分点，区间跨过零。现有结果能支持试用分类层调整，不能据此断定哪种方向稳定占优。

| 比较 | 步幅 | Top-1 | 改对 | 改错 | 增减与 95% 区间，百分点 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 原始 C → 标签 | 0.125 | 67.71% | 338 | 223 | +1.15 [0.72, 1.59] |
| 原始 C → 蒸馏 | 0.25 | 67.58% | 367 | 265 | +1.02 [0.54, 1.49] |
| 标签 → 蒸馏 | 同上 | 67.58% | 226 | 239 | −0.13 [−0.53, 0.28] |

这次的标签组和蒸馏组都以训练阶段已蒸馏的同一个学生为基础。“仅用标签”只描述最后一次分类层更新。逐类看，蒸馏调整后 52 个类别进步，10 个持平，38 个退步。单个总分会掩盖这些差异。

[测试前冻结](https://github.com/dchhhhhhh/Paper2Agent/commit/e7aad31) · [拟合候选](heads/20/fit.json) · [逐图重放摘要](heads/20/verified.json) · [按类别配对计分](heads/20/paired.json)

## 复核方法

在仓库根目录运行 `python -B -X utf8 -m evidence.accuracy.dkd.head_score --epoch 20`。如果本地备有项目的 CIFAR-100 材料，再加入 `--official` 可逐张核对预测和原始标签。区间来自[按真实类别分层的 5,000 次配对重采样](../PAIRS.md)。测试图相同，模型共享训练过程，区间不反映换训练种子的波动。

自行重现时先做[原模型训练、校准与测试](README.md)，然后执行下面的命令。实际拟合与计分分开，可在中间核对选项并保存测试前记录。`$base` 和 `$dest` 分别是原任务目录和长训练输出目录。

```powershell
$epoch = 20
python -B -X utf8 -m paperflow.quality.classifier_fit --base $base --root $dest --epoch $epoch
python -B -X utf8 -m evidence.accuracy.dkd.head_score --root $dest --epoch $epoch --fit-only --official
python -B -X utf8 -m paperflow.quality.classifier_eval --base $base --root $dest --epoch $epoch
python -B -X utf8 -m evidence.accuracy.dkd.head_score --root $dest --epoch $epoch --write --official
```
