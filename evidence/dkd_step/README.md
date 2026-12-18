# DKD 单批次实验：学生实际收到了哪些学习信号？

Paper2Agent 已经在 Traffic 以外的第二个任务上，完成从论文规格到生成模型、真实前向、反向、一次参数更新和独立核验的流程。本轮只从 CIFAR-100 训练集取 64 张图片，学习的是学生网络的参数。没有更新语言模型、训练教师或读取测试集。相同条件的重放从初始状态重新开始。

## 这次是谁完成了什么

- 上一轮模型读过 [DKD 原文](https://arxiv.org/abs/2203.08679)。本轮程序重新提取了 PDF，校验卡片、论文、分析请求摘要和三处证据位置，并复用了[规格草稿](../generalization/dkd/draft.json)中方法与训练部分。公开配置补充了论文未给出全部细节的模型结构和输入接口。
- 一次新的[生成调用](generated/generation.json)给出了[师生网络和两项损失](generated/candidate.py)。生成时没有提供评分器、验证小例子或参考源码。调用原始响应保存在本地，提取出的代码与归档源码一致。检查代码后将允许执行的 SHA-256 存入[复核记录](review.json)。
- 工程代码负责读取数据、加载权重、固定教师状态、执行 SGD 和保存证据。[独立核验器](oracle.py)只参与检查，使用 NumPy 双精度公式和解析梯度，不用生成代码给自己判分。真实运行记录见 [report.json](run/report.json)，独立复算和反例见 [audit.json](audit.json)。
- 这是为 DKD 配置的受控实验。核验器和单步训练器仍包含该任务的明确假设。它证明现有分析流程能够延伸到一种不同的训练方式。判断能否自动适应未见论文，还要冻结系统后用其他任务验证。

## 1. 一次参数更新

使用 CPU、PyTorch 2.5.1、NumPy 2.1.2、4 个线程和种子 20261218。根据 [mdistiller 的模型约定](https://github.com/megvii-research/mdistiller/blob/master/mdistiller/models/cifar/resnet.py#L221-L226)，教师和学生有相同的三个阶段宽度，各阶段残差块数分别是 5 和 1。学生随机初始化。训练集无放回抽取 64 个样本，随机裁剪、水平翻转和通道标准化后将同一张量交给师生。具体索引、裁剪坐标、翻转标志和输入摘要都在运行报告中。

| 检查对象 | 实际结果 |
| --- | --- |
| 教师 ResNet32×4 | 7,433,860 个参数。严格载入第 240 轮的 172 个已有张量。旧版权重没有 34 个 BatchNorm 批次计数器，按 PyTorch 兼容规则初始化并冻结 |
| 学生 ResNet8×4 | 1,233,540 个参数，32 组参数张量全部发生变化，参数增量 L2 范数为 0.0993655133 |
| 教师状态 | 所有模块保持 eval，无教师梯度，前后参数和缓冲区各自的 SHA-256 相同 |
| 学生更新 | 独立核对首次 SGD 更新，逐元素最大绝对差 5.96×10⁻⁸。重新加载学生权重后的参数和缓冲区摘要与保存时相同 |
| 运行覆盖 | 训练输入 [64,3,32,32]，两份分类输出均为 [64,100]，没有测试准确率 |

按[作者的训练配置](https://github.com/megvii-research/mdistiller/blob/master/configs/cifar100/dkd/res32x4_res8x4.yaml)使用 SGD，学习率 0.05、动量 0.9、权重衰减 0.0005。首次更新的动量历史为空，核对式为 θ₁ = θ₀ − 0.05 × (梯度 + 0.0005 × θ₀)。仅凭这一步无法验证动量的跨步累积。

## 2. 两项蒸馏损失和各自的梯度都要正确

[论文算法 1](https://arxiv.org/pdf/2203.08679#page=5)把分类概率分成两部分。TCKD 比较师生对“真实类和所有其他类”的二分类分布。NCKD 把真实类移除，再把其余 99 类各自归一化后比较。真实类由样本标签决定。两个 KL 散度均按教师到学生的方向计算，先在类别维求和，再按样本平均。本记录的两个分量已包含温度平方，温度为 4。

| 分量 | 生成的 PyTorch 实现 | 独立双精度结果 | 损失绝对差 | 对学生输出求导的最大绝对差 |
| --- | ---: | ---: | ---: | ---: |
| TCKD | 8.63343239 | 8.63343277 | 3.77×10⁻⁷ | 1.10×10⁻⁸ |
| NCKD | 1.89081752 | 1.89081742 | 1.07×10⁻⁷ | 8.04×10⁻¹⁰ |

依据[作者默认权重](https://github.com/megvii-research/mdistiller/blob/master/mdistiller/engine/cfg.py#L154-L159)和[损失预热实现](https://github.com/megvii-research/mdistiller/blob/master/mdistiller/distillers/DKD.py#L60-L76)，本次选择训练轮次 1，蒸馏权重为 1/20。该值仅代表这一轮的设置。

```text
L = CE + (1/20) × (TCKD + 8 × NCKD)
  ≈ 4.709628 + 0.05 × (8.633432 + 8 × 1.890818)
  ≈ 5.897627
```

独立复算总损失为 5.8976266842，与训练程序相差约 1.93×10⁻⁷。学生分类输出上，交叉熵梯度范数为 0.1245125，预热后蒸馏项梯度范数为 0.0127012。两个向量相加后核对了实际联合梯度。

**为什么还要查梯度？** 在保存的真实输出上，故意保留 NCKD 数值并把回传梯度置零。该版本通过了损失数值检查，却在梯度检查中出现 0.004535 的最大误差，被拒绝。即使只靠交叉熵也能让学生参数发生变化，所以“参数更新了”不足以验证蒸馏是否有效。

## 3. 为什么要解耦？

令 p 表示教师经温度缩放后分配给真实类的概率。把传统知识蒸馏的 100 类 KL 散度按真实类与其余类分组，可以得到[原文式 5](https://arxiv.org/pdf/2203.08679#page=3)的逐样本恒等式。

```text
传统 KD = TCKD + (1 − p) × NCKD
本任务 DKD = TCKD + 8 × NCKD
```

在传统 KD 中，教师越有信心，学生从其余类别的相对关系中获得的信号就越弱。DKD 把这项权重改为独立可设。计算传统项时必须先在每个样本上乘以 1 − p，再取平均。

固定真实批次的学生输出和教师其余 99 个分数，仅给每张图片的教师真实类分数加上 T × ln 2。这样会把真实类相对于其他类的概率比 p/(1−p) 加倍。这个对照发生在存档输出上，没有再更新参数。

| 统计量 | 原始输出 | 只提高教师对真实类的信心 |
| --- | ---: | ---: |
| 温度缩放后教师真实类平均概率 | 0.225100 | 0.357906 |
| TCKD | 8.633433 | 16.569546 |
| 传统 KD 中其他类的贡献 | 1.408109 | 1.146135 |
| DKD 的 NCKD 分量，尚未乘以 8 | 1.890817 | 1.890817 |

传统 KD 的分解式在两个条件下的逐样本最大误差均小于 2.3×10⁻¹⁴。预期保持不变的是其他类别内部的相对关系和 NCKD 分量。总损失会随 TCKD 变化。这个实验检验了机制，无法据此判断 DKD 的最终测试准确率是否优于传统 KD。

## 4. 复查与重放

在仓库根目录执行。第一条只读已保存的 [师生输出](run/logits.npz)和已复核的代码，依赖 PyTorch 与 NumPy，无需下载训练集、教师权重、论文或重新调用模型。第二条运行全部单元测试。

```powershell
python -B -X utf8 -m evidence.dkd_step.analyze
python -B -X utf8 -m unittest discover -s tests -q
```

如需真正重跑，使用仓库 requirements.txt 的训练环境。数据与权重已在本机准备好，远端检出时根据[任务卡](../../examples/reproducebench/dkd/task.json)放置以下材料。哈希见 [review.json](review.json)。

- 论文为 [arXiv 2203.08679](https://arxiv.org/pdf/2203.08679)。复用了第一轮跨论文分析的同一份 PDF。
- [CIFAR-100 Python 版](https://www.cs.toronto.edu/~kriz/cifar.html)归档 MD5 为 eb9058c3a382ffc7106e4002c42a8d85。只提取 cifar-100-python/train，训练文件 MD5 与 [torchvision 清单](https://github.com/pytorch/vision/blob/main/torchvision/datasets/cifar.py#L138-L144)相符。完整任务卡预检还会要求测试文件，单批次入口不检查或使用它。
- [DKD 官方权重包](https://github.com/megvii-research/mdistiller/releases/tag/checkpoints)中 cifar_teachers/resnet32x4_vanilla/ckpt_epoch_240.pth 与 [RepDistiller 的分发地址](https://github.com/HobbitLong/RepDistiller/blob/master/scripts/fetch_pretrained_teachers.sh)下载文件逐字节一致。未核对 ReproduceBench 整包内的副本。

```powershell
python -B -X utf8 distillation_step.py --card examples/reproducebench/dkd/task.json --config examples/reproducebench/dkd/step.json --bundle evidence/dkd_step/generated --review evidence/dkd_step/review.json --out ../work/my_dkd_step
```

每次重放使用新目录。实际同机重放的 report.json、logits.npz 和 student_after.pt 均与第一次逐字节相同。学生权重保存在本机，未加入 Git。换运行环境后应比较数值和实际状态，文件摘要可能不同。

如需重新生成源码，单独执行下方命令。它会调用项目已有的 Codex 接口，只提交实验描述、结构接口、方法和训练要求。需要 pypdf 6.21.4 与本次提取结果一致。新候选须单独检查，原复核记录只绑定已检验的源码。程序不会自动执行未经检查的模型回复。

```powershell
python -B -X utf8 distillation_generate.py --card examples/reproducebench/dkd/task.json --config examples/reproducebench/dkd/step.json --analysis evidence/generalization/dkd --out ../work/my_dkd_generation
```

下一项值得做的实验是连续多批次训练和中断恢复对照。先核对学生权重、动量、随机状态、采样次序和预热系数能否恢复。之后再冻结完整训练协议，训练 240 轮并用独立测试集评估学生。
