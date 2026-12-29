# Paper2Agent

**[第二台电脑验收 · Issue #4](https://github.com/dchhhhhhh/Paper2Agent/issues/4)**　[下载独立复现包和收集脚本](acceptance/README.md) · [查看课程试评报告](evidence/course/report.md) · [核对同学回执与新增尝试](evidence/course/README.md)

在仓库根目录使用 Python 3.12 运行 `python -B -X utf8 -S -m paperflow.course check`，无需数据或模型账户即可复核两篇 CPU 归档的三项对齐分、执行成功率和性能差距。新机器的训练验收记录单独提交。

Paper2Agent 将论文要求、生成代码、独立检查、定向修复和 CPU 训练放在同一份任务记录中。工作台支持 iTransformer / Traffic-96 窄模型和 DKD / CIFAR-100 单轮实验。两套验证器来自先前按论文独立生成、审核并冻结的版本。

**[查看准确率与质量对照](evidence/accuracy/README.md)**　用同一批实现检查错误能否被发现和修复，再分别对照 [Traffic 的模型宽度](evidence/accuracy/traffic/README.md)、[DKD 的学习率与训练时长](evidence/accuracy/dkd/LENGTH_RESULTS.md)与[原文证据排序](evidence/accuracy/retrieval/README.md)。扩展训练使用独立的 CPU 命令，沿用工作台已核验的代码和材料。

## 先选要验证的问题

| 要验证什么 | 可复查的结果 | 从哪里开始 |
| --- | --- | --- |
| Agent 能否拦下会破坏训练的实现 | 23 份已知梯度断路中，原流程放行 14 份。加入局部重连后 23 份都复测通过，10 份正常对照也通过 | [改动前后与证据](evidence/accuracy/paths-v2/README.md) |
| 同一套 iTransformer 实现能否预测得更准 | 两个确认种子，单模型测试 MSE 均值从 0.488323 降到 0.405149。用训练数据重拟合输出层后为 0.403028 | [只训练一个模型](evidence/accuracy/traffic/SINGLE.md) · [宽度、学习率和平均的对照](evidence/accuracy/traffic/README.md) |
| DKD 用 CPU 怎样提高分类准确率 | 同为 60 轮，末段线性降学习率从 4 轮延至 12 轮，原始学生单次 Top-1 从 73.79% 升至 74.53%。用训练集调分类层后单次为 75.02%，加翻转推理为 75.51% | [训练一组](evidence/accuracy/dkd/SIXTY_STUDENT.md) · [逐图对照](evidence/accuracy/dkd/LENGTH_RESULTS.md) |
| 没有具体问题时，先读哪几段 | 四篇论文各选 15 段，总词数相同。方法优先覆盖 14/20 条参考，分章等距覆盖 10/20。额外位置的命中减少两条，默认保留分章等距 | [初读入口](paperflow/README.md) · [补读方法的得失](evidence/accuracy/retrieval/FOCUS_RESULTS.md) |
| 注意力能否帮忙定位论文依据 | QASPER 开发集前三段任一命中由 518/888 变为 587/888。等权汇总也命中 587 题，无法单独归功于跨段注意力 | [检索对照与迁移边界](evidence/accuracy/retrieval/README.md) |

上表的验收、预测、分类和定位证据分别计分。Traffic 的均值取两次独立训练各自的测试误差。DKD 的两个视图由同一个学生分别读取原图和水平翻转图，需要两次推理。两个任务都保留原始复现结果。这里的扩展训练使用课程项目的 CPU 配置。

## 打开本地复现工作台

在仓库根目录执行以下命令，用浏览器打开 [本机工作台](http://127.0.0.1:8765)。默认任务保存在本机 `.paperflow`。前端无外部脚本，无需安装 Node。准备数据请向下查看对应实验的材料说明。

```powershell
python -m pip install -r requirements-web.txt
python -m paperflow.web
```

选择“新建复现任务”。初次体验可以使用“本地复核”，勾选注入错误，实际运行独立检查和本地替换复测。选择“重新阅读并生成”时会通过本机已登录的 Codex CLI 从论文提取要求并生成受限的张量程序。启动长训练前请先检查材料、源码、复测证据和运行范围。

[任务操作与命令行说明](paperflow/README.md) · [生成与修复](paperflow/generation.py) · [训练准入与证据](paperflow/validation.py) · [CPU 训练与审计](paperflow/training.py)

两项[真实运行与完整验收证据](evidence/p0_live/README.md)记录了正常实现、受控错误、修复前后检查及最终 CPU 结果。无需模型服务或原始数据即可运行 `python -B -X utf8 -m evidence.p0_live.check`，从提交的计算图重建实现，并检查准入判断及计分算术。原始预测复算和独立训练需要完整材料。

[课程要求与分工](evidence/course_bridge/COURSE.md) · [训练前诊断演示](evidence/course_bridge/README.md) · [三轮研究汇总](evidence/RESULTS.md) · [验证器离线重放](evidence/matched_controls/REPLAY.md)

## 环境与快速检查

从仓库根目录运行。开发环境为 64 位 Python 3.12。新环境先安装 CPU 版 PyTorch 和[项目依赖](requirements.txt)。已装有兼容 CPU 环境时可直接运行检查。

```powershell
python -m pip install torch==2.5.1 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements.txt
python -B -X utf8 -m evidence.course_bridge.trial
```

最后一条命令核对七份历史模型源码与两套自动检查的记录。若要用合成输入重新执行这 14 次检查，加 `--replay`。只复核归档或运行上述演示都无需 Traffic 数据、模型服务或 GPU。

## 先跑可暂停的 CPU 训练

两个任务共用 `train-cpu` 和 `status`。先按[材料准备、断点恢复和核验指南](evidence/cpu_training/README.md)放好文件，再任选一组运行。每次新任务使用空目录。首次尝试可在训练命令末尾加 `--pause-after 4`，恢复时将这个选项换成 `--resume`。

**DKD / CIFAR-100** 本机已完成 1 轮全部 50,000 张图片训练，测试答对 1,686 / 10,000，Top-1 为 **16.86%**。[从权重重放](evidence/cpu_training/dkd/audit.json)与原始输出逐项一致。240 轮长程实验需另用 `cpu_240.json` 和全新目录。

```powershell
python prepare_dkd_cpu.py
python -u run_experiment.py train-cpu --card examples/reproducebench/dkd/task.json --config examples/reproducebench/dkd/cpu.json --run ../dkd-one
python run_experiment.py status --run ../dkd-one
python verify_dkd_cpu.py --run ../dkd-one --replay
```

**Traffic-96** 用 4 层、8 头、宽度 512 和全部 862 个变量，先分段跑 2 步。本机已在[第 32 步保存断点](evidence/cpu_training/traffic/receipt.json)，尚无全规模测试 MSE。短时计时推算 10 轮训练和验证约 25.5 小时，与 DKD 并行时仅训练就预计约 31.8 小时。详见[计时与恢复记录](evidence/cpu_training/README.md)。

```powershell
python -u run_experiment.py train-cpu --card examples/itransformer_traffic/task.json --config examples/itransformer_traffic/cpu_full.json --run ../traffic-full --pause-after 2
python run_experiment.py status --run ../traffic-full
```

## Traffic-96 数据与历史窄模型复跑

### 1. 准备数据并检查一批真实训练样本

按[ReproduceBench 官方实验说明](https://github.com/AI9Stars/AutoReproduce/blob/e1a6c9220fadd9f6fae3b5e891eda7fe18989223/evaluation/exp_config.py#L36-L46)，任务使用过去 96 小时预测未来 96 小时的 862 个变量。[任务卡](examples/itransformer_traffic/task.json)中的相对路径从 `examples/itransformer_traffic/` 解析。仓库包含论文和加载器，需从[作者的单文件下载入口](https://huggingface.co/datasets/thuml/Time-Series-Library/resolve/main/traffic/traffic.csv?download=true)取得约 136 MB 的 CSV，保存到 `examples/itransformer_traffic/materials/traffic.csv`。

| 本地文件 | 核验依据 |
| --- | --- |
| `materials/paper.pdf` | [论文 v4](https://arxiv.org/abs/2310.06625v4)，25 页。SHA-256 为 `83e889795af52c672090255493266e3ea93e7b2a32c528f58074f2f9f757ffc5`。 |
| `materials/traffic.csv` | [作者团队发布的 Traffic CSV](https://huggingface.co/datasets/thuml/Time-Series-Library/blob/main/traffic/traffic.csv)。完整文件的 SHA-256 为 `cb06463d56fa17d87f47027cd9389ceae82a69eddee51cdb61480e120dab0b16`。 |
| `materials/itransformer_loader/` | 原仓库的 `data_factory.py`、`data_loader.py`、`utils/timefeatures.py` 和 MIT 许可证。未引入模型或训练答案。见 [作者仓库固定版本](https://github.com/thuml/iTransformer/tree/c2426e68ca13f74aaec08045c5c724d8ad328124)。 |

```powershell
Get-FileHash -Algorithm SHA256 examples/itransformer_traffic/materials/traffic.csv
python -X utf8 check_task.py examples/itransformer_traffic/task.json
```

对照表中 SHA-256 核实文件。预检不调用模型。成功时返回 `train_batch_checked`，输入形状为 `[2,96,862]`，标签的 144 步含 48 步历史与 96 步预测目标。缺数据时程序指出 `data_path` 并返回 `waiting_for_input`，补齐文件后可重新检查。需要保留报告时加 `--report 本次检查.json`，使用新的文件名。

[历史批次记录](evidence/first_train_batch.json) · [缺数据示例](evidence/missing_data.json) · [数据来源和许可](examples/itransformer_traffic/materials/SOURCES.md)。这里使用论文作者发布的 CSV 和加载器，尚未逐项比对 ReproduceBench 整包。

### 2. 复跑宽度 32 的历史对照

每次训练使用新的输出目录，完整预测文件约 1.13 GB。以下两种历史入口均使用窄模型配置，断点续训仅适用于上面的 `train-cpu`。

**复用已有源码。** 直接运行训练器，从随机初始化开始训练，保留原有生成记录。下面指定的输出目录与仓库中的历史运行分开。

```powershell
python experiment_runner.py --card examples/itransformer_traffic/task.json --model runs/quality_reviewed_01/model.py --config examples/itransformer_traffic/cpu_first_run.json --out runs/retrain_traffic96/fit
python verify_run.py --out runs/retrain_traffic96/fit --report runs/retrain_traffic96/verification.json
```

这条复算命令核对本次训练产物。要追溯原始 CSV 和本次模型生成记录，请使用下面的完整流程。

**从论文重新生成。** 需要已登录的 Codex CLI。第一条命令会将任务说明与论文选页提交给模型，复审后生成实现。第二条检查关键机制并训练，第三条独立复算测试 MSE，核对原始 CSV 真值与生成记录。

```powershell
python run_experiment.py generate --card examples/itransformer_traffic/task.json --config examples/itransformer_traffic/cpu_first_run.json --run runs/my_traffic96
python run_experiment.py train --card examples/itransformer_traffic/task.json --run runs/my_traffic96
python verify_run.py --out runs/my_traffic96/fit --card examples/itransformer_traffic/task.json --report runs/my_traffic96/verification.json
```

在同一次新运行中，可将第一条命令的 `generate` 换为 `all`，跳过单独的 `train` 命令。模型生成和 PyTorch 使用不同解释器时，通过 `--python` 指定 PyTorch 解释器。查看 `workflow.jsonl`、`calls/`、`fit/training.jsonl` 和 `fit/metrics.json` 了解进度、调用与结果。CLI 没有返回金额时，费用保留为空。

### 3. 查看结果与处理失败

[CPU 窄模型历史运行](runs/quality_reviewed_01/verification.json)的测试 MSE 为 **0.4880739101**。该配置使用两层、两头、宽度 32 和前馈宽度 64。每轮覆盖 12,089 个训练窗口，每个窗口随机取 172 个变量。训练 10 轮后按验证 MSE 选权重，验证和测试都覆盖全部 862 个变量，测试共 3,413 个窗口。MSE 按训练集统计量标准化后的尺度计算。这个数值只适用于当次运行。

新建的 Traffic 生成任务默认采用 `--protocol reviewed`。规格有冲突时停下等待复核。训练前仅对明确的方法错误发起修复，最多两次，每次重新检查。证据不足时保留候选交人工复核。各版本的代码与检查结果位于 `quality/candidate_*/`。

若想在正式训练前手动核查，先执行 `check`。仅在有明确错误报告时运行 `repair`，再执行 `check`。正常使用 `train` 或 `all` 会自动处理。

```powershell
python run_experiment.py check --card examples/itransformer_traffic/task.json --run runs/my_traffic96
python run_experiment.py repair --card examples/itransformer_traffic/task.json --run runs/my_traffic96
```

使用 `--protocol baseline` 新建对照任务，或运行 `python compare_method_checks.py` 复查历史样例。见[实验方案](evidence/quality_study/PROTOCOL.md)与[修复报告](evidence/quality_study/RESULT.md)。

## 论文里的关键要求如何变成检查

从[课程演示](evidence/paper_search/COURSE.md)可以跟着一个真实例子，核对论文页码、注意力轴错误、内部数值差异和历史修复结果。下面的只读命令用仓库中的 PDF 检索段落，然后回查以前生成的引文。不需要数据集、GPU 或大模型服务，输出文件应为新路径。

```powershell
python -B -X utf8 paper_search.py --card examples/reproducebench/forecast/task.json --review evidence/auto_verification/itransformer/extract/mechanisms.json --out ../forecast-evidence.json
python -B -X utf8 -m evidence.paper_search.score
```

首条命令默认使用 BM25。可选的 CPU 交叉编码器在 QASPER 开发集上提高了明确问题的证据命中率，但也会漏掉本文档中的关键原文。详见[注意力重排对照和应用边界](evidence/paper_search/README.md)。保留全文分析，检索结果仅供复核。

## 其他论文与验证器研究

新版任务卡可按任务类型检查材料和分析论文。下面两条命令无需训练数据或模型服务。

```powershell
python -X utf8 check_task.py examples/reproducebench/simvp/task.json --plan
python -X utf8 -m evidence.generalization.verify
```

准备论文 PDF 后可用 `run_experiment.py analyze` 建立索引，添加 `--invoke` 才会请求模型分析。规格草稿、单批次更新、合成输入机制验证和完整训练测试分别报告。Traffic 的旧版生成入口只接受其原始任务卡。

| 研究问题 | 历史实验、逐例证据与重放 |
| --- | --- |
| 换论文后哪些步骤可以复用 | [跨论文分析](evidence/generalization/README.md) · [DKD 的 64 张真实图片单批次实验](evidence/dkd_step/README.md) |
| 如何从论文生成验证程序 | [iTransformer 与 DKD 首轮对照](evidence/auto_verification/README.md) · [离线复核](evidence/auto_verification/REPLAY.md) |
| SimVP 与 TDGNN-w 迁移表现如何 | [三轮盲测](evidence/transfer_blind/README.md) · [机制提取](evidence/transfer_blind/EXTRACTION.md) · [逐例证据](evidence/transfer_blind/MATRIX.md) · [重放](evidence/transfer_blind/REPLAY.md) |
| 独立审核能否发现误判 | [生成规则](verifier_design.py) · [实验报告](evidence/verification_upgrade/README.md) · [逐例对照](evidence/verification_upgrade/MATRIX.md) · [误拒原因](evidence/verification_upgrade/DIAGNOSTICS.md) · [重放](evidence/verification_upgrade/REPLAY.md) |
| 如何选择观测位置、验证跳连 | [主实验](evidence/verifier_cycle/README.md) · [示例图解](evidence/verifier_cycle/GUIDE.md) · [逐例对照](evidence/verifier_cycle/MATRIX.md) · [故障定位](evidence/verifier_cycle/LOCALIZATION.md) · [重放](evidence/verifier_cycle/REPLAY.md) |
| 论文没写清楚时如何提问 | [补充作者实现](evidence/reference_scope/README.md) · [自动选择问题](evidence/auto_scope/README.md) |
| 自动追踪能否帮助修订 | [反馈对照](evidence/observation_repair/README.md) · [自动观测](evidence/auto_observation/README.md) · [反馈回归](evidence/automatic_feedback/README.md) |
| 如何保留以前的检出能力 | [历史回归](evidence/retained_checks/MATRIX.md) · [等价写法与单错改写](evidence/retained_checks/PANELS.md) |
| 如何区分真正检出与误拒 | [双对照方案](evidence/matched_controls/PROTOCOL.md) · [判读标准](evidence/matched_controls/INTERPRETATION.md) · [结果与局限](evidence/matched_controls/README.md) · [逐例判定](evidence/matched_controls/MATRIX.md) |
| 检出变化来自哪种改写 | [分组复算](evidence/matched_controls/SENSITIVITY.md) · [诊断记录](evidence/decision_trace/README.md) |

SimVP、TDGNN-w 的上述研究使用小规模合成输入。最近一组留出实现中，严格检出分别为 1/4、4/4。这两个数字只衡量该组错例上的验证能力，不能推断未见论文的完整复现成功率。

## 测试与离线复核

| 目标 | 额外材料 | 命令 |
| --- | --- | --- |
| 最近留出集的三项计分 | Python 标准库即可 | `python -B -X utf8 -m evidence.matched_controls.sensitivity` |
| 重新计算三轮研究汇总 | 无需外部数据或模型 | `python -B -X utf8 -m evidence.research_check` |
| 复核已保存的 DKD 师生输出 | 无需 CIFAR-100 | `python -B -X utf8 -m evidence.dkd_step.analyze` |
| 验证器、归档与研究报告测试 | 无需训练数据 | `python -B -X utf8 -m unittest discover -s tests -p "test_verifier*.py" -q` |
| 全项目测试，含真实 Traffic 批次 | 需上文的 `traffic.csv` | `python -B -X utf8 -m unittest discover -s tests -q` |

需要列出每条用例时用 `-v` 替换 `-q`。若 `test_real_batch.py` 报告缺少 `data_path`，请先检查 CSV 文件位置。
