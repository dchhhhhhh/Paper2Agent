# DKD 只训练一条路线

已有一份通过检查、在 CPU 上实际训练一轮并复算成功的 DKD 任务时，可以直接继续。代码沿用该任务的论文实现、训练许可、学生、冻结的教师、优化器动量与随机数状态。原有的单轮任务保持不变。数据准备见[工作台](../../../paperflow/README.md)。如果尚无原任务，用下面两条命令启动。

```powershell
python -B -X utf8 -m paperflow new dkd --name student
python -B -X utf8 -m paperflow run student --train
```

## 一条命令得到学生模型

已用 20 轮的完整断点重放，重新从训练图片估计统计量。与原来的配对实验比较，62 个参数和缓冲区张量逐项相同。两份压缩包顶层目录名不同，所以保留[两份原始指纹与内部对照](student-20-ema/weights.json)。逐图重算后，单视图认对 6,656 张，双视图认对 6,728 张，全部类别和分数文件都与原记录相符。这里复用了同一条训练轨迹。[学生重放实测](student-20-ema/verified.json)可用 `python -m evidence.accuracy.dkd.student_replay --epoch 20` 复核。

```powershell
$base = '.paperflow/student'
$out  = '../long-student'
python -B -X utf8 -m paperflow.quality.dkd_student --base $base --out $out --endpoint 24
```

默认训练至 24 轮，最后四轮逐步降低学习率，只生成所选线路的模型和成绩。CPU 为四线程，可能需要十几个小时。在同一目录再次执行原命令时，会检查输入、读取最近的完整断点并接着运行。指定独立的空输出目录，或者继续同一个已有的长程任务。不要把输出放进原任务、Git 证据目录或其他研究任务。

| 终点 | 走过的训练阶段 | 两个补充对照中省去的分支 |
| --- | --- | --- |
| `--endpoint 20` | 固定学习率直到蒸馏预热完成 | 不进行后续训练 |
| `--endpoint 24` | 20 轮预热，最后四轮线性降学习率 | 不训练 24 轮恒定组 |
| `--endpoint 48` | 预热后继续以 0.05 训练到 44 轮，只在第 45 至 48 轮线性降低 | 不训练 24 轮线性组或 48 轮恒定组 |

若先运行 24 轮线性组，之后改为 48 轮，后者从第 20 轮断点开始补齐恒定部分。它不接在已降低学习率的学生之后。上述路径均在[20 轮](../PROTOCOL.md)、[24 轮](../BUDGET.md)和[48 轮](../HORIZON.md)对照中有明确定义，原作者训练为 240 轮。

## 第 24 轮的单模型选择

同一个训练断点可以交付两种学生。最后四轮已降低学习率时，原始学生 A 在原图上得到 **71.16%**，再加水平翻转是 **72.05%**。参数平均并重估统计量的 C 分别为 69.56% 和 70.69%。两份文件重载后均与各自的配对实验逐张一致。[原始学生与翻转对照](RAW_RESULTS.md)保留每一项变化的改对和改错数。[平均学生重放](student-24-ema/verified.json)可用 `python -m evidence.accuracy.dkd.student_replay --epoch 24` 复核。

在已有通过检查的单轮任务上，显式指定 `raw` 即可保留末轮参数与统计量。下面的第二条命令用于复核，无需再训练。想复核 C 可以把两条命令中的 `raw` 都改为 `ema`。两个模式可以共用训练断点。

```powershell
python -B -X utf8 -m paperflow.quality.dkd_student --base $base --out $out --endpoint 24 --weights raw
python -B -X utf8 -m paperflow.quality.dkd_student --base $base --out $out --endpoint 24 --weights raw --verify-only
```

## 第 48 轮交付哪一份

若希望提高单次推理的准确率，优先选择**末段降低学习率、保留原始学生 A、仅按训练标签调整最后一层**。若 CPU 时间有限，可沿用第 24 轮的同一方案。这里的三种学生均复用各自的训练断点，测试分数只用于报告。

| 48 轮学生 | 原图单次推理 | 原图与镜像各推理一次 | 本地交付物 |
| --- | ---: | ---: | --- |
| 平均后重估统计量 C | 71.71% | 72.41% | `student-48-ema/C.pt` |
| 保留末轮参数与统计量 A | 73.39% | 73.66% | `student-48-raw/A.pt` |
| 只调整 A 的分类层 L | **73.99%** | **74.27%** | `student-48-adjusted/L.pt` |

已从同一条训练路线分别重建交付物。[C 的内部状态](student-48-ema/weights.json)与[原始学生 A](student-48-raw/weights.json)各自对应的 62 个张量均和成对实验完全相同。文件封装不同，所以另存每个张量的指纹。[C 的预测](student-48-ema/verified.json)与原配对实验逐图一致。[L 的训练内选择与核验](ADJUST_RESULTS.md)记录了每个候选步幅和改对、改错的图片数。不要把 L 的双视图得分写成原始 DKD 的单次推理成绩。

只交付 A 和 L 时，使用已通过单轮复核的任务和独立长程目录。完成第一个命令后才开始拟合分类层。`fit` 只读训练图片，固定步幅后用 `score` 计分。在相同目录运行 `verify` 可重算已有 L 的输出。

```powershell
$base = '.paperflow/student'
$out = '../long-student'
python -B -X utf8 -m paperflow.quality.dkd_student --base $base --out $out --endpoint 48 --weights raw
python -B -X utf8 -m paperflow.quality.student_adjust --base $base --out $out --endpoint 48 --action fit
python -B -X utf8 -m paperflow.quality.student_adjust --base $base --out $out --endpoint 48 --action score
python -B -X utf8 -m paperflow.quality.student_adjust --base $base --out $out --endpoint 48 --action verify
```

只想查看已提交的逐图比较，用 `python -B -X utf8 -m evidence.accuracy.verify --group dkd`。这一步不会重新训练。

## 看结果和重放

默认 `--weights ema` 使用从第 1 轮末开始的指数平均副本。对固定 8,192 张不做增强的训练图片重新估计批归一化统计量。`--weights raw` 直接使用末轮参数和统计量。两个选项独立保存，不会自动挑选测试成绩高的权重。

- `student-24-ema/C.pt` 是可以加载的学生模型状态。原始学生在 `student-24-raw/A.pt`。实际目录名随终点改变。
- `plan.json` 记录源文件和断点、参数及缓冲区指纹、训练轮数和校准方案。`verified.json` 中的 `original.top1` 为原图 Top-1 百分数，`two_views.top1` 为原图和水平翻转图的分类分数平均后的 Top-1 百分数。后一种每张图多一次前向计算。
- 加 `--prepare-only` 会在生成模型后暂停，不做测试。加 `--verify-only` 可重算校准统计量、重新加载学生并核对全部预测。两种参数不可同时设置。缺少已完成任务的预测文件会明确报错，不会补训练。

```powershell
python -B -X utf8 -m paperflow.quality.dkd_student --base $base --out $out --endpoint 24 --verify-only
Get-Content -Encoding utf8 "$out/student-24-ema/verified.json"
```

想对比同一终点的恒定和线性组时，使用[配对实验命令](README.md)。原研究执行两种方案并在测试前同时冻结。本命令服务于实际单模型使用，若要单独开展一次新对照，应另建研究目录以免提前看到某一组的测试分数。
