# 怎样判断 Paper2Agent 有没有进步

先看系统能不能把论文要求落实到正确的实现，再看训练出的模型能不能把未来车流预测得更准、把图片分得更准。两类成绩分开记录。第三个问题是读论文时能否更快找到依据。

在仓库根目录按[工作台说明](../../paperflow/README.md)安装依赖，执行 `python -m paperflow.web`。打开[质量对照实验](http://127.0.0.1:8765/#research/quality)可以浏览随 Git 发布的记录。使用 `--studies ../study` 可切换到自己生成的本机数据。空缺项不计作零分。每项以冻结文件和已复算的测试记录为准。

## 针对实际问题选择路径

- **判断生成的实现是否可信。** 先看[局部重连前后](paths-v2/README.md)和[计算图修改](../../paperflow/reconnect.py)，再看[八份真实实现的坐标复查](diagnosis-v7/README.md)。单独修好验证器不会改变一份已经正确的实现的预测精度。
- **提高 Traffic-96 预测精度。** 参考[从修复后的任务训练一条轨迹](traffic/SINGLE.md)，使用宽度 256、末四轮降低学习率和参数平均。额外的输出层只使用训练数据。两次确认的单模型测试 MSE 均值为 0.403028。用[第六轮断点](traffic/FORK.md)和[完整的验证集对照](traffic/README.md)区分容量与学习率的作用。
- **安排 DKD 的训练和交付。** [第 24 轮](dkd/README.md)的恒定与末段降低组在单视图下相差 10.72 个百分点。保留原始统计量的 A 优于在该终点重新校准的版本。[调整原始学生](dkd/ADJUST_RESULTS.md)把单视图从 71.16% 提高到 72.14%。[平均模型的对照](dkd/HEAD_RESULTS.md)和[增加一次翻转推理](dkd/RAW_RESULTS.md)分别报告。
- **追查论文依据。** 在[章节与全文检索对照](retrieval/SECTION_RESULTS.md)中核对问题、原文和所在页。课程资料只有四篇，短语覆盖不能代表数学机制提取正确率。对陌生论文仍需独立评估。

## 用五个例子理解判断依据

| 问题 | 看什么 | 怎么读 |
| --- | --- | --- |
| 能运行就能训练吗 | [梯度回归](paths-v2/README.md)与[初始样本](paths/PAIRED.md) | 有些代码能算出正确的数值，却切断学生或某个分支的训练信号。23 个这类已知错误中，原流程放行 14 个。新流程在原位置重连 23 个，全部复测通过。10 个正确对照保留。 |
| 直接换成一整段正常代码不就好了吗 | [另外 40 个组合样本](paths/COMPOSITION.md) | 在预算内 24 个错误上两种修复都能通过。局部重连保留了 24 份原写法，整段替换保留 0 份。超出局部预算的 8 例暂停。这是保留改写的能力，不能算作多修对 24 例。 |
| 换模型还能用吗 | [多方向](transfer/CONFIRMATION.md)、[方向平衡](transfer/BALANCED_RESULTS.md)、[候选位置独立复查](transfer/ISOLATION_RESULTS.md) | 四种模型接口上的 125 个新增故障，完整定位由 113 个增至 123 个。新增的 10 个都来自 SimVP。20 个正常对照均通过。四篇都已参与开发，不能据此预测对陌生论文的错误率。 |
| 更微弱的错也能发现吗 | [局部复查的 96 个新条件](transfer/LOCAL_RESULTS.md) | 64 个故障中，原方法能检出 58 个、准确定位到张量 57 个。只对待核项增加局部测量后，分别为 64 个和 63 个。两种方法各通过全部 32 个正常对照。 |
| 真实任务怎么查错 | [四条任务的八个实现版本](diagnosis-v2/README.md) | 新方向确认过两个 DKD 记录的学生分数失配。Traffic 同一断点可影响很多上游参数，回到原计算图看局部干预。注意力轴写反也可以有自洽导数，仍须核对原文公式。 |

**可自动执行的范围。** 现在工作流只会对有充分证据、符合受限算子契约的断路作局部改动。独立验证和真实小批量都要重跑。新诊断命令及四接口挑战单独报告，不签发训练许可。对新论文仍须准备任务接口、独立审核生成的验证程序、确认可执行范围。

## 其他实验分别回答什么问题

- [Traffic 预测与复算](traffic/README.md)对照容量、学习率、指数平均。宽度提升到 128 或 256 前先检查[独立验证程序的适用范围](width/README.md)。[组合预测与残差校准](INFERENCE.md)、[单独拟合最后一层](READOUT.md)是不同的补充实验。
- [DKD 分类与复算](dkd/README.md)在同一条训练轨迹上分开测量延长训练、重新估计批归一化统计量、参数平均、翻转推理。主比较为 20 轮。[补充实验](BUDGET.md)从相同断点各追加 4 轮。作者配置为 240 轮。
- [论文证据检索](retrieval/README.md)中，同样只展示三段，QASPER 开发集任一命中由 518/888 增至 587/888。单独换成等权平均也能命中 587 题。在四份课程论文里，关键词命中 7/20 条存档短语，学习排序命中 6/20 条。扩展跨段注意力之前先核对实际材料。[训练细节](retrieval/METHOD.md)、[空正文处理](retrieval/EMPTY.md)和[四份课程资料的迁移回归](retrieval/COURSE_PLAN.md)分别记录。
- [配对汇总口径](PAIRS.md)保留改对和改错的样本数，按图片类别或连续的时间块检查波动。按论文聚类分析检索结果。重复运行不计入样本总数。

## 无需训练的复查

在项目根目录执行 `python -B -X utf8 -m evidence.accuracy.verify --group agent`，可以一次核对实现、修复及四接口的定位统计。可选的 `--width` 会用 CPU 重新执行两套已审核的验证程序。所有训练和排序实验的轻量记录齐全后，移除 `--group agent` 可同时检查检索、预测和分类。任一预定文件缺失会返回失败，不会只报告已完成的子集。可加 `--verbose` 查看各条命令与详细输出，或加 `--official` 使用本机 CIFAR-100 测试标签核对分类预测。

在项目根目录执行。下列脚本复查证据和数值关系，完整生成及训练仍需要相应环境和材料。

```powershell
python -B -X utf8 -m evidence.p0_live.check
python -B -X utf8 -m evidence.accuracy.width.check
python -B -X utf8 -m evidence.accuracy.paths.audit
python -B -X utf8 -m evidence.accuracy.paths.review
python -B -X utf8 -m evidence.accuracy.transfer.score
python -B -X utf8 -m evidence.accuracy.transfer.confirm_score
python -B -X utf8 -m evidence.accuracy.transfer.challenge_score
python -B -X utf8 -m evidence.accuracy.transfer.isolate_score
python -B -X utf8 -m evidence.accuracy.transfer.local_score
python -B -X utf8 -m evidence.accuracy.local_check
```
