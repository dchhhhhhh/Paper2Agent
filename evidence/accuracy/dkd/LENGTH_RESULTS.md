# 把降学习率的时间留足，60 轮 DKD 单次识别达到 74.53%

目标是用 CPU 在 CIFAR-100 上训练一个学生模型。等量训练时，把末段线性降学习率从 4 轮延至 12 轮，原始学生在 10,000 张测试图上**多判对 74 张**。如果只看 48 轮和 60 轮、都留 4 轮降学习率，准确率仅增加 0.40 个百分点，这个差值的重采样区间包含零。

[事先的判断规则](LENGTH.md) · [训练输入与冻结检查](length_audit.py) · [测试前锁定的两条路线](https://github.com/dchhhhhhh/Paper2Agent/commit/ba98f15addd55cebeb886cb7d5953175cd87b7c7) · [24 组逐类比较](length/paired.json) · [只训练一组](SIXTY_STUDENT.md)

## 如何选用成绩

| 训练方案 | 原始学生，原图 | 调整分类层，原图 | 原始学生，双次 | 调整分类层，双次 |
| --- | ---: | ---: | ---: | ---: |
| 48 轮，末 4 轮降 | 73.39% | 73.99% | 73.66% | 74.27% |
| 60 轮，末 4 轮降 | 73.79% | 73.95% | 74.25% | 74.75% |
| 60 轮，末 12 轮降 | **74.53%** | **75.02%** | 75.06% | 75.51% |

课程复现展示优先报告第一列。若目标是提高单次推理准确率，可交付第二列中的学生 L。分类层调整沿用[预先定义的更新](ADJUST.md)，只用 40,000 张训练图片拟合方向，再用另外 10,000 张训练图片选步幅。两组均选 0.125，只改最后一个线性层的权重和偏置。训练过程中学生已经见过这 50,000 张图片，因此选步幅的子集只能作训练内选择。双次推理分别读取原图和水平翻转图，平均两次分类分数，额外增加一次前向计算。

[AutoReproduce 的 ReproduceBench 表 7](https://arxiv.org/pdf/2505.20662#page=13)列出作者重新运行官方实现所得的 74.56%。这里原始单次结果比该数值低 0.03 个百分点。该差值只说明数值接近。项目沿用了 ResNet32×4 教师和 ResNet8×4 学生，采用 CPU、60 轮和末段线性衰减。[DKD 官方配置](https://github.com/megvii-research/mdistiller/blob/master/configs/cifar100/dkd/res32x4_res8x4.yaml)有 240 轮和三次阶梯衰减。额外调整和增加推理次数更改了方案，不能据此宣称超过官方算法。

## 数值变化来自哪里

长末段组的调整后单次成绩和原始双次成绩只差 4 张。两种做法在 502 张图上的对错不同，另有 2,156 张在四个版本上都错。[查看交叉比较与仍待解决的错误](OVERLAP.md)。

[冻结教师的后续对照](TEACHER_RESULTS.md)显示，2,156 张共同错图中，教师分对 741 张。全测试集另有 497 张原始学生答对、教师答错。这些对照只用于理解错因。

| 后者相对前者 | 改对 | 改错 | Top-1 变化，百分点 | 按类别配对重采样中间 95% |
| --- | ---: | ---: | ---: | ---: |
| 60 轮原始学生，末 4 轮 → 末 12 轮 | 306 | 232 | +0.74 | +0.29 至 +1.19 |
| 原始学生，48 轮 → 60 轮，均末 4 轮降 | 364 | 324 | +0.40 | −0.11 至 +0.90 |
| 原始学生，48 轮末 4 轮 → 60 轮末 12 轮 | 385 | 271 | +1.14 | +0.65 至 +1.64 |
| 60 轮末 4 轮，原始 → 调分类层 | 210 | 194 | +0.16 | −0.23 至 +0.55 |
| 60 轮末 12 轮，原始 → 调分类层 | 202 | 153 | +0.49 | +0.12 至 +0.86 |
| 60 轮末 12 轮，调分类层，单次 → 双次 | 197 | 148 | +0.49 | +0.13 至 +0.84 |

第一行是事前确定的主比较。7,147 张两者都对，2,315 张两者都错。100 个类别中 55 类提高，27 类下降，18 类不变。其余比较用于解释各步骤，不按测试集选权重。每次在 100 个真实类别内分别有放回取 100 张，两个预测保持配对，共 5,000 次。区间反映这两个固定模型对测试图片组成的敏感程度，不能估计重新初始化与训练的波动。两组之前已用过同一个测试集做其他研究，不能把本次当作首次接触这些图片。

## 训练和核对

同一个第 48 轮恒定学习率断点提供权重、动量和随机数状态。上表第一行用的是另一条末段降低路线。两组从第 49 轮分别再训练 12 轮，每组 9,384 次更新，合计额外处理 1,200,000 个训练样本。两边每一轮的顺序、增强后的输入、标签相同，第一步更新和末尾随机状态一致，冻结教师保持不变。两组的累计学习率也随之改变，不能把效果完全归因于开始降学习率的时刻。

[短末段训练](length/short/freeze.json) · [长末段训练](length/long/freeze.json) · [长末段的分类层选择](length/long/evaluation/plan.json) · [单次与双次原始学生](length/long/evaluation/A/verified.json) · [单次与双次调整后学生](length/long/evaluation/L/verified.json)

**交付路径复核。** 两组都从保存的 A 和 L 权重重新测试，原图与翻转结果、配对计数及区间均与首次运行一致。再将长末段的训练断点复制到独立目录，不带任何拟合和测试文件，也不复制另一组结果。从[单模型入口](SIXTY_STUDENT.md)重新拟合并推理，A、L 各 62 个参数或缓冲张量完全相同。5 万张训练图的两份数组、每个模型的两份测试分数和两份类别预测均逐字节一致。[核对程序](delivery_check.py)复核了交付单与 22 个文件。这次验证了断点恢复后的拟合与推理，未重复训练 60 轮。

仓库保留各组的类别预测、逐类配对表以及训练与模型指纹。大数组、图像、教师和学生权重留在本机。根目录执行第一条命令，可以从已发布的 100 个类别分组重算各组差值及区间。备好 CIFAR-100 后再执行第二条，可从官方标签和类别预测重新建立每张图片的判定。

```powershell
python -B -X utf8 -m evidence.accuracy.dkd.length_score
python -B -X utf8 -m evidence.accuracy.dkd.length_score --official
```

若要重做成对实验，先按[已有第 48 轮对照](README.md)完成共享的恒定断点以及第 48 轮 A、L 的记录。下方使用相同的任务和对照目录，另行交付只需上方的单组入口。

```powershell
python -B -X utf8 -m evidence.accuracy.dkd.length_run --base $base --out $dest --arm short
python -B -X utf8 -m evidence.accuracy.dkd.length_run --base $base --out $dest --arm long
python -B -X utf8 -m evidence.accuracy.dkd.length_eval --base $base --out $dest --action fit
python -B -X utf8 -m evidence.accuracy.dkd.length_score --root $dest --official --fit-only
python -B -X utf8 -m evidence.accuracy.dkd.length_eval --base $base --out $dest --action score
python -B -X utf8 -m evidence.accuracy.dkd.length_score --root $dest --official --write
python -B -X utf8 -m evidence.accuracy.dkd.length_eval --base $base --out $dest --action verify
```
