# 在 CPU 上训练和恢复论文模型

从仓库根目录执行。先按[环境说明](../../README.md)安装 Python 3.12、PyTorch 2.5.1 CPU 和项目依赖。两张任务卡都复用 Agent 先前生成、经过审核的源码，重新初始化待训练的网络。本次没有调用大模型、更新大模型参数或自动切换设备。模型服务离线也能运行。

| 任务 | 新运行选择 | 评价时机 |
| --- | --- | --- |
| DKD / CIFAR-100 | [1 轮](../../examples/reproducebench/dkd/cpu.json)或[240 轮](../../examples/reproducebench/dkd/cpu_240.json)，每轮 50,000 张图片、782 次 SGD 更新 | 固定最后一轮学生权重，在全部 10,000 张测试图上统计 Top-1 正确数 |
| iTransformer / Traffic-96 | [全规模](../../examples/itransformer_traffic/cpu_full.json)，10 轮、每轮 12,089 个窗口、756 次 Adam 更新 | 每轮用 1,661 个验证窗口选权重，训练结束后对 3,413 个测试窗口复算 MSE |

## DKD 训练

### 本机单轮结果

**测试 Top-1 为 16.86%，共答对 1,686 / 10,000 张图片。** 本轮在第 4 步主动暂停，随后从该断点恢复。完成 782 次更新，覆盖全部 50,000 张训练图片。冻结学生后对 157 个测试批次计分。单轮试验的蒸馏预热权重仅为 0.05，不据此判断 240 轮复现的性能。

| 检查 | 可复核的结果 |
| --- | --- |
| 训练是否生效 | [冻结记录](dkd/frozen.json)显示首步两个蒸馏分量的值与梯度均通过独立检查，32/32 个学生参数张量更新。教师参数和缓冲区指纹保持不变。 |
| 是否按原计划恢复 | [输入与环境](dkd/inputs.json)、[逐次事件](dkd/workflow.jsonl)和[进度](dkd/progress.json)记录了第 4 步暂停、恢复和第 782 步冻结。 |
| 是否能复算 | [原始计分](dkd/verification.json)与[独立核验](dkd/audit.json)均为 1,686 张正确。重新加载本地学生权重，全部 10,000 × 100 个类别分值的最大绝对差为 0。 |

累计训练 1,482.891 秒，约 24 分 43 秒，不含最终测试。其间有其他 CPU 任务并行。按此速度线性外推，240 轮约需 98.9 小时，实际耗时会随机器负载变化。单轮与长程任务使用独立目录。

只复算归档分数时，准备下方官方测试文件即可。下列命令从已上传的 [10,000 个预测类别](dkd/classes.npy)重数正确数，文件只含预测类别。仓库未包含图像、真实标签、完整分值或本次学生权重。

```powershell
python verify_dkd_cpu.py --run evidence/cpu_training/dkd
```

### 准备数据并从头运行

执行 `python check_task.py examples/reproducebench/dkd/task.json --plan` 可查看材料缺口和 `reviewed_cpu`。通用论文分析只产出计划，故 `plan.training_supported` 仍为 false。仅与已审核记录逐字节匹配的 DKD 卡会另列可用 CPU 配置。预检材料通过后才能实际训练。

下载 [DKD 论文](https://arxiv.org/pdf/2203.08679)、[CIFAR-100 Python 版](https://www.cs.toronto.edu/~kriz/cifar-100-python.tar.gz)和[教师权重](https://shape2prog.csail.mit.edu/repo/resnet32x4_vanilla/ckpt_epoch_240.pth)。也可从 [mdistiller 的 cifar_teachers.tar](https://github.com/megvii-research/mdistiller/releases/download/checkpoints/cifar_teachers.tar) 取 `cifar_teachers/resnet32x4_vanilla/ckpt_epoch_240.pth`。示例假设三个文件已按下列名称放在上级目录。已有材料只需执行第二条命令。

```powershell
python prepare_dkd_cpu.py --archive ../cifar-100-python.tar.gz --teacher ../ckpt_epoch_240.pth --paper ../paper.pdf
python prepare_dkd_cpu.py
```

[准备脚本](../../prepare_dkd_cpu.py)校验文件摘要，仅读取压缩包中的两个指定文件。检查结果应有四项 `verified`。若有同名但内容不同的文件，脚本停止，保留原文件。首次确认的材料来源见[早期实验记录](../dkd_step/README.md)。

```powershell
$job = @('run_experiment.py','train-cpu','--card','examples/reproducebench/dkd/task.json','--config','examples/reproducebench/dkd/cpu.json','--run','../dkd-one')
python -u @job --pause-after 4
python run_experiment.py status --run ../dkd-one
python -u @job --resume
python verify_dkd_cpu.py --run ../dkd-one --replay
```

[学生网络和损失](../dkd_step/generated/candidate.py)来自已有生成记录。教师 ResNet32×4 使用指定权重，学生 ResNet8×4 从随机初始化开始。训练用批量 64，保留最后 16 张。首步独立核对两个蒸馏分量与 SGD 更新，保存断点时核对教师权重和缓冲区。蒸馏项权重从第 1 轮的 1/20 逐渐升至第 20 轮的 1，首轮结果只能回答短程训练是否跑通。240 轮配置固定第 150、180、210 轮降低学习率，使用新目录从头训练，不能改写单轮任务。

`verification.json` 中的 `test.value` 以百分数表示。复核命令从原始测试标签重数答对的图片，`--replay` 额外加载本地 `student.pt`、重算全部输出并核对 `logits.npy`。加 `--export ../dkd-receipt` 可将不含图像和权重的记录写入新目录。接收者用 `python verify_dkd_cpu.py --run ../dkd-receipt` 和本地官方测试文件重新计分。公开预测类别只支持重算分数。

## Traffic-96 训练

本机已从第 1 步和第 2 步各恢复一次，在第 32 步暂停。覆盖 512 个训练窗口，尚未完成第 1 轮，也未计算测试 MSE。前两步的训练损失与独立连续计时运行逐项相同。读回本机检查点，52 组 Adam 状态均在第 32 步，模型数值有限，随机数状态已保存。见[逐次事件](traffic/workflow.jsonl)、[进度](traffic/progress.json)、[断点摘要](traffic/receipt.json)及[配置](traffic/config.json)。

累计训练 484.844 秒，当时 DKD 也在运行。按这个速度外推 7,560 次更新约 31.82 小时，不含整轮验证、测试与复算。单独计时的 25.5 小时使用两次更新和两个验证批次估算，含验证、不含测试。两次测量的负载与计时范围不同，都仅供安排设备用时。

根据[项目数据说明](../../README.md)准备 `examples/itransformer_traffic/materials/traffic.csv`。使用[已有模型源码](../../runs/quality_reviewed_01/model.py)，4 层、8 头、宽度 512，训练和评测都用全部 862 个变量。每次 2 个窗口，累计至有效批量 16。微批控制峰值内存，浮点累加顺序和 dropout 随机掩码可能与一次计算 16 个窗口不同。完整预测约 1.13 GB，另需留出数据、权重和断点空间。

```powershell
$job = @('run_experiment.py','train-cpu','--card','examples/itransformer_traffic/task.json','--config','examples/itransformer_traffic/cpu_full.json','--run','../traffic-full')
python -u @job --pause-after 2
python run_experiment.py status --run ../traffic-full
python -u @job --resume --pause-after 32
python run_experiment.py status --run ../traffic-full
```

[计时试验](../traffic_cpu_probe/README.md)给出短时测量。用本机保存的进度估算总时长，再决定何时继续。下面第一条会运行至 10 轮结束并自动复算，第二条再从保存的预测、原始 CSV 和生成记录独立核验，输出文件需为新路径。

```powershell
python -u @job --resume
python verify_run.py --out ../traffic-full/fit --card examples/itransformer_traffic/task.json --report ../traffic-full/recheck.json
```

核对 `status=verified`、`test_shape=[3413,96,862]`、`test_elements=282432576`，以及 `reported_mse`、`test_mse` 与 `absolute_mse_difference`。每个变量先用训练集的均值和标准差标准化。历史窄模型测试 MSE 0.4880739101 仅作对照。全规模沿用组内固定学习率、随机种子、10 轮训练以及生成实现，和论文作者公开代码的训练协议仍有差异。

## 两个任务共用的恢复规则

- 新建任务使用空目录。每次启动前先检查任务卡和材料。已有断点时，沿用同一份卡、配置、代码、环境和目录，加 `--resume`。默认在第一步、每 32 步和每轮结束时保存。意外退出后，从最近写完的断点重做未保存的部分。
- `--pause-after N` 指整个任务累计第 N 次更新，必须大于当前步数且小于总步数。长任务可按时间分段。DKD 的断点为 `latest.pt`，Traffic 的断点为 `fit/latest.pt`。二者包含模型、优化器、训练进度及随机数状态。检查点未上传，另一台机器需要从头开始或另行核对并转移完整工作目录。
- `status` 输出最后一条已写事件和保存的更新数，不表示进程当前一定在运行。剩余小时数按累计训练时间推算，未包含最终测试。用 `workflow.jsonl` 查中断与恢复记录。训练更新达到 100% 后，仍需检查 `verification.json`。
- 缺材料先补齐。若检查点丢失，或上次运行已完成，入口拒绝续跑，保留原目录。不要把新配置或新任务写入旧目录。SimVP 与 TDGNN-w 的机制研究仍单独记录，不提供未经验证的训练入口。
