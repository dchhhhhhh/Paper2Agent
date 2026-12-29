# 统一课程评价

[查看两篇逐项评分](report.md) · [原始汇总 JSON](report.json) · [试评约定](PROTOCOL.md) · [同学验收任务](https://github.com/dchhhhhhh/Paper2Agent/issues/4)

老师选题课件第 10 页把方法对齐、执行成功和性能差距分开。这里用 [P0 受控修复后的两次交付](../p0_live/README.md) 测试这个区分。例如 DKD 的五项蒸馏机制在混合评审中共得 100 分，实际只训练 1 轮，测试命中 1,784/10,000。和 74.56% 的参考值相差 56.72 个百分点。按课件除以 17.84%，差距为 317.94%。所以判断实现与论文接近，仍需要单独说明训练规模和模型效果。

## 在项目根目录离线核对

使用 Python 3.12，不需要 PyTorch、数据集或模型账户。

```powershell
python -B -X utf8 -S -m paperflow.course check
```

程序读取[尝试清单](plan.json)，复核每轮的输入、准入、修复链、训练记录、实测指标和六份独立评分，重算后与 JSON 和 Markdown 两份报告核对。若要在工作台查看，按[本地运行说明](../../paperflow/README.md)启动，进入“质量对照实验 → 验证与修复 → 课程复现评价”，展开某次尝试及评分项，可见分项理由、候选和参考代码行、两本调用账。

- [论文层](judges/traffic-repair/paper.json)对照复审过的五项主张，不提供作者代码。代码层仅比较作者实现与候选的结构、模块、训练和实验完整性。混合层同时提供五项主张和参考实现。三个分数均为百分制，各自独立，主看混合层。
- [参考清单](../../paperflow/course/references.json)记录关键点、页码、作者仓库提交与逐文件指纹。候选中的 `model.py` 指向许可选中的 `r{revision}.py`。本轮见 [Traffic 源码](../p0_live/itransformer/r1.py) 和 [DKD 源码](../p0_live/dkd/r1.py)。其余候选文件路径从项目根目录开始。作者实现分别在 [iTransformer](https://github.com/thuml/iTransformer/tree/c2426e68ca13f74aaec08045c5c724d8ad328124) 和 [mdistiller](https://github.com/megvii-research/mdistiller/tree/a08d46f10d6102bd6e3f258ca5ac880b020ea259)。
- 本轮为回顾性试评，两项各一次，预算从首次请求 CPU 训练算到完成独立核验，包含其间的暂停与重试。时间不含前期模型生成。预先已有其他扩展训练结果，没有用它们替换本批成绩。评分理由来自模型，程序核查条目、范围和引用位置，仍需人工核实其解释。没有新抽取论文关键点或验证评审模型的跨次稳定性。
- 课程模块只统计任务凭据中的复现调用和独立外评请求。三次外评失败均没有用量回报。计费单价、实际货币账单和优化对照尚缺，不能计算费用节省比例。详见[选题课件第 9 页对应的后续工作](../course_bridge/COURSE.md)。

## 验收同学交回的结果

请同学按[独立包说明](../../acceptance/README.md)完成训练和本机 audit。以下是收到两个 ZIP 后由本仓库维护者执行的只读检查。先将回执放入仓库外的 `../returned`，解压到两个新的空目录。不要执行同学提交的脚本。

```powershell
Expand-Archive -LiteralPath ../returned/dkd-receipt.zip -DestinationPath ../returned/dkd
Expand-Archive -LiteralPath ../returned/traffic96-receipt.zip -DestinationPath ../returned/traffic96
python -B -X utf8 -S -m paperflow.course inspect --profile dkd --run ../returned/dkd --allow-receipt --budget-seconds 3600
python -B -X utf8 -S -m paperflow.course inspect --profile itransformer --run ../returned/traffic96 --allow-receipt --budget-seconds 3600
```

此处 3,600 秒仅演示同一预算下的核算。若对方电脑超时，仍保留实测指标和日志，另行判断是否通过功能验收。轻量回执核对发布清单、代码与配置指纹、环境、训练事件、输出摘要和指标算术，拒绝直接沿用包内历史日志。它不含权重和完整预测，也不能独自证明是谁执行了训练。另核对同学提交的 audit 输出。单次 inspect 不调用模型，三项外评分保持未评。将同学独立执行的成绩和原任务分开保存，不能把旧分数补给新任务。

## 添加一批自己的尝试

1. 在仓库外建立新的实验目录，事先写好 `plan.json`，结构参照[样例](plan.json)。将 `budget_basis` 改成 `prospective`，约定秒数、统一模型和全部尝试。各项 `id` 与 `source` 不能重复。路径相对于清单文件。每项 `source` 指向包含 `task.json` 的工作台任务目录，`reviews` 指向这一轮的新评审回执目录。未评的尝试可以省去 `reviews`。
2. 用下方可选外评命令处理有可核验候选的尝试。目录缺失、错误中止、预算超时或评审缺失的尝试都要保留。不要因一次失败重写清单。
3. 运行下列命令，在新目录写入报告。退出码 0 表示报告生成成功，执行成败请看每项 `execution.success`。四项检查必须同时通过。任何未评分项都会使其所在论文和总体的该项均分保持未评。其他维度仍计算。

```powershell
python -B -X utf8 -S -m paperflow.course score --plan ../evaluation/plan.json --out ../evaluation/results
```

同一模型的多份回执若复用同一次评审，不得当作独立抽样。完整本地任务还会核验权重与预测的文件指纹。此命令不重新推理。大文件未进入 Git，仓库仅允许固定 P0 发布记录使用归档摘要。轻量回执需要另加 `--allow-receipt`，不应与本地完整运行合并解释。

## 需要新的模型外评时

以下步骤与上面的离线核对分开。第一条命令从作者仓库联网下载固定版本源码，作为文本保存在仓库外。第二条命令重建已发布评审的完整输入指纹，无需再次调用模型。

```powershell
python -B -X utf8 -S -m paperflow.course fetch --references ../evaluation/references
python -B -X utf8 -S -m paperflow.course check --references ../evaluation/references
```

使用已登录且有权调用计划模型的 Codex CLI。下面以新 DKD 任务 `dkd-01` 为例，运行目录、评审原始日志和回执目录都应与清单相符。显式传入 `--send` 会向模型发送候选源码、配置、相关主张或作者参考文本，可能产生费用。请先确认拥有发送权限。Traffic 将 `--profile` 换为 `itransformer` 并给出该次尝试的独立路径。

```powershell
python -B -X utf8 -S -m paperflow.course judge --profile dkd --run ../evaluation/runs/dkd-01 --budget-seconds 3600 --references ../evaluation/references --work ../evaluation/private/dkd-01 --out ../evaluation/judges/dkd-01 --send
```

网络中断后可用原命令重试。已经落盘的有效评分不重复请求。已有三份原始评审时，把 `judge` 改为 `pack` 并去掉 `--send` 即可离线整理回执。原始提示、响应和 stderr 只保存在仓库外，公开回执只保留结构化评分、调用元数据及指纹。评审与训练使用分开的入口，生成和修复不接收参考答案。
