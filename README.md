# Paper2Agent

**课程项目**　[按老师要求核对现状、剩余工作和两人分工](evidence/course_bridge/COURSE.md) · [演示如何发现能运行的注意力错误](evidence/course_bridge/README.md)

**[三轮实验汇总](evidence/RESULTS.md) · [最新对照与局限](evidence/matched_controls/README.md) · [原始判定](evidence/matched_controls/MATRIX.md) · [离线重放](evidence/matched_controls/REPLAY.md)**

Paper2Agent 对不同论文采用同一套生成、独立审核和回归流程。每篇论文的具体验证程序由模型生成。最新一次留出中，SimVP 新程序能在 4 个错例中区分 3 个和它们的正确对照，但有两个正确改写仍未完整通过。要求所有相关正确版本都完整通过时，只剩 1/4。TDGNN-w 沿用原程序，严格检出 4/4。两篇均已在开发中使用。这组结果衡量新写法下的判断能力，没有验证陌生论文上的整体效果。

在仓库根目录执行 `python -B -X utf8 -m evidence.research_check` 可从归档重新计算汇总，无需模型连接或训练数据。

若只想复核最新一轮，可用 Python 标准库运行 `python -B -X utf8 -m evidence.matched_controls.sensitivity`。[按正确改写分组复算](evidence/matched_controls/SENSITIVITY.md)显示，去掉共用同一份融合改写的两个错例后，SimVP 两个版本的各项检出数都相同。[完整重放](evidence/matched_controls/REPLAY.md)另行执行了 107 条记录，15 份文件与原结果逐字节一致。

[冻结后的诊断](evidence/decision_trace/README.md)给出一个关键例子。最后一条分支的 1,920 个单位响应都从 +1 变成了 −1，程序却仍报告坐标误差为零。位置解码时用实测响应消去了增益，因而没有独立检验加减号。诊断记录与正式成绩分开保存。

## 从 GitHub 下载后如何测试

下列命令从仓库根目录运行。开发环境为 Python 3.12。除只读的分组复算外，建议先执行 `python -m pip install -r requirements.txt`。

| 想核实的内容 | 所需数据 | 命令 |
| --- | --- | --- |
| 最新留出集的三项计分 | 仓库内的 JSON，Python 标准库即可 | `python -B -X utf8 -m evidence.matched_controls.sensitivity` |
| 本轮验证器、归档与研究报告 | 只需仓库文件，无需补充数据集 | `python -B -X utf8 -m unittest discover -s tests -p "test_verifier*.py" -q` |
| 全项目测试，含真实 Traffic 批次 | 还需下文的 `traffic.csv` | `python -B -X utf8 -m unittest discover -s tests -q` |

若 `test_real_batch.py` 报告 `waiting_for_input` 且指出缺少 `data_path`，请先按下文说明补齐 Traffic 文件。上表的前两项不依赖它。若要逐例重新执行实验，见[完整重放方法](evidence/matched_controls/REPLAY.md)。

## 用写法相近的正确代码检查验证程序

在[上一轮开发的六组数据](evidence/retained_checks/MATRIX.md)上，三份自动修订都放行了 17/17 份正确 SimVP 实现，检出 27/27 份错误。换一组实现后，三份修订都把其中一个跳连错接问题放行了。另一个错例虽然被拒绝，验证程序却以同一理由拒绝了对应的正确代码。[按实际计算还原两种写法](evidence/retained_checks/PANELS.md)可以看到，单看运算次数和张量大小为什么不够。

因此在[双对照实验](evidence/matched_controls/PROTOCOL.md)中，同一项检查必须同时认可母版和相近的正确改写，才能凭它拒绝相似的错误实现。再把[检出与定位能力](evidence/matched_controls/INTERPRETATION.md)分开记录。所有实验保留未过关的版本。

## 验证器能否发现自己选错了观测位置

在 SimVP 与 TDGNN-w 上，模型独立生成验证程序、等价写法和单错实现。开发阶段允许从匿名反馈修订，冻结后另测四组新留出。共 28 个实现。SimVP 入选程序对正确实现的误拒由 2 个降至 0 个，完整通过由 4/6 升至 5/6。TDGNN-w 维持 6/6。两篇新旧入选程序各自都能区分 8/8 个错误。SimVP 三份初稿的稳定性仍有问题，完整放行从 12/18 次降到 8/18 次。

从[主实验](evidence/verifier_cycle/README.md)进入[逐例对照](evidence/verifier_cycle/MATRIX.md)、[故障定位](evidence/verifier_cycle/LOCALIZATION.md)和[重放指南](evidence/verifier_cycle/REPLAY.md)。[带图的示例](evidence/verifier_cycle/GUIDE.md)解释了为什么第一块特征和四块特征的总和可能带着相同的来源标签，以及怎样核对真正进入下一层的值。这些是指定小配置上的验证程序实验，没有重新训练预测模型。

另有两项独立的 SimVP 对照。给定三个查询方向，[补充作者实现](evidence/reference_scope/README.md)能识别论文未充分规定的三个选择。[让模型自主选择问题](evidence/auto_scope/README.md)后，重复提问集中在同三类性质，错过这三个已知差异。提供已问清单可以在其他历史样本上扩大覆盖，也可能增加误放。

[修订反馈对照](evidence/observation_repair/README.md)从上述一次误拒出发。只给检查结果时，三份修订中两份修好误拒，并在三个新错例上检出 5/9 次。再给中间值的记录，三份都修好，保留原有四项检出，新组检出 9/9 次。原程序在新组也能检出 3/3，这次验证的是修订时保住原有能力。

随后用[自动观测工具](evidence/auto_observation/README.md)复查 130 次运行。不预填函数和变量名，工具也能找回等价实现被误拒时的两个张量，并定位曾经被捕获的异常。它只能提供诊断线索。130 次返回的检查结果和原说明均未改变。

将定位结果用于[自动反馈的追加回归](evidence/automatic_feedback/README.md)，三份修订都解决了同一处误拒，保住原来四个检出，三个目标错误在三次修订中检出 9/9 次。这是已知样本。验证程序只检查三个前向问题，仍会放行 9/15 个历史错例，不能单独决定是否启动训练。

## 生成验证程序后，先用独立样本审核

两篇论文沿用同一套[生成规则](verifier_design.py)，每篇独立生成三次。SimVP 已知错例中，连续三轮检出的从 5/8 增至 7/8，时序梯度截断和首次上采样替换均被稳定检出。换成四个新错例后，只有部分梯度截断被其中两轮发现，入选程序还误拒了一种等价归一化写法。TDGNN-w 的八个原错例和三个新错例均连续三轮检出。详见[实验报告](evidence/verification_upgrade/README.md)、[逐例对照](evidence/verification_upgrade/MATRIX.md)、[误拒原因](evidence/verification_upgrade/DIAGNOSTICS.md)和[离线重放](evidence/verification_upgrade/REPLAY.md)。

## SimVP 与 TDGNN-w 的三轮迁移盲测

固定上轮通用提示和生成流程，从两篇论文分别独立生成三轮验证程序。两篇曾做过论文分析，验证器没有见过本轮新实现和隐藏错误。16 种错例中，仅看输出有 7 种连续三轮检出，开放内部计算和梯度后有 13 种。TDGNN-w 的 8 个错例三轮均检出。SimVP 只有 5 个错例稳定检出，且没有一个正确实现能连续三轮通过机制验证。参见[完整实验报告](evidence/transfer_blind/README.md)、[机制提取对照](evidence/transfer_blind/EXTRACTION.md)、[逐例证据](evidence/transfer_blind/MATRIX.md)和[离线重放说明](evidence/transfer_blind/REPLAY.md)。

## 从论文生成独立验证程序

使用 iTransformer 和 DKD 做了[首轮对照实验](evidence/auto_verification/README.md)。给定论文、任务和调用接口，Agent 提取关键机制，再独立生成两种验证程序。在通过基础运行检查的 13 个历史错例上，只看输出能区分 6 个，允许核对内部计算和梯度能区分 13 个。两组都误拒了 1 个历史正确样本。两篇论文都来自之前的开发任务，陌生论文上的效果有待验证。

按[复核说明](evidence/auto_verification/REPLAY.md)可离线重放 22 个版本上的 44 次检查，无需重新训练或调用模型。每次使用新的输出目录。

## 跨论文分析与原有基线

新入口支持按任务类型规划、检查材料和从论文提取待复审规格。已在 ReproduceBench 的 DKD、SimVP、TDGNN-w 上实跑论文分析。初次分析的证据、待确认项及后续盲测设计见 [跨论文研究记录](evidence/generalization/README.md)。

DKD 另有一条经过代码检查的[单批次实验](evidence/dkd_step/README.md)。已在 64 张真实 CIFAR-100 训练图像上跑完一次学生参数更新、损失与梯度核验、教师置信度对照和相同条件重放。SimVP 与 TDGNN-w 已用小规模合成输入检查关键机制，尚未进行数据集训练。运行 `python -B -X utf8 -m evidence.dkd_step.analyze` 可直接用保存的师生输出复核 DKD，无需下载数据或调用模型。

在仓库根目录运行以下命令。第一条只读卡片并列出待补材料，第二条复核合成小例子，都无需模型和训练数据。

```powershell
python -X utf8 check_task.py examples/reproducebench/simvp/task.json --plan
python -X utf8 -m evidence.generalization.verify
```

准备好对应论文 PDF 并安装 requirements.txt 后，可用 `run_experiment.py analyze` 读取全文。默认不调用模型，显式添加 `--invoke` 才会提交论文和实验说明。研究输出始终保留为草稿。旧版生成和训练只接受历史无版本卡。

## Traffic-96 第一次开发验收记录

本轮只处理 iTransformer 在 Traffic 上的 96 步多变量预测。给定论文 PDF、实验说明、数据和加载器，用户要能用一条命令确认材料彼此匹配，并拿到一个真实训练批次。缺少材料时，程序返回具体字段，补齐后可以用同一张任务卡重试。

## 运行示例

在本 README 所在目录运行。示例已填写相对于任务卡的路径，从其他目录启动时也可传入任务卡的绝对路径。

```powershell
python -X utf8 check_task.py examples/itransformer_traffic/task.json
python -X utf8 -m unittest discover -s tests -v
```

本地验证使用 Python 3.12。新环境可先执行 `python -m pip install -r requirements.txt`。这一阶段使用 CPU，无需配置模型服务。若要保存结果，在第一条命令末尾加 `--report 本次检查.json` 并使用新的文件名。标准输出是 JSON，加载器的提示写入标准错误。

## 任务范围与示例输入

| 项目 | 约定 |
| --- | --- |
| 目标 | Traffic，多变量预测。观察过去 96 个小时，标签包含 48 小时的已知历史和 96 小时的未来值。后续正式评价指标为测试集 MSE。 |
| 输入 | 任务卡 `examples/itransformer_traffic/task.json`。其中 `paper_path`、`data_path`、`dataloader_path` 分别指向论文、CSV 和受信任的本地加载器源码入口。 |
| 本轮输出 | 一份输入问题清单，或一份训练批次记录，包括训练窗口数、张量形状、时间轴、数据有限性和历史重叠检查。 |
| 完成边界 | `train_batch_checked` 仅表示数据接口已接通。论文语义分析、模型生成、训练权重、测试 MSE 和方法忠实度属于后续运行。 |

任务设置取自 [ReproduceBench 官方实验说明](https://github.com/AI9Stars/AutoReproduce/blob/e1a6c9220fadd9f6fae3b5e891eda7fe18989223/evaluation/exp_config.py#L36-L46)。本轮使用论文作者公开的 Traffic 单文件与数据加载器。这条数据来源可独立核验；与 ReproduceBench 整包内的文件逐项比对仍待开展。

### 示例材料来源

| 本地文件 | 核验依据 |
| --- | --- |
| `materials/paper.pdf` | [论文 v4](https://arxiv.org/abs/2310.06625v4)，25 页。SHA-256 为 `83e889795af52c672090255493266e3ea93e7b2a32c528f58074f2f9f757ffc5`。 |
| `materials/traffic.csv` | [作者团队发布的 Traffic CSV](https://huggingface.co/datasets/thuml/Time-Series-Library/blob/main/traffic/traffic.csv)。完整文件的 SHA-256 为 `cb06463d56fa17d87f47027cd9389ceae82a69eddee51cdb61480e120dab0b16`。 |
| `materials/itransformer_loader/` | 原仓库的 `data_factory.py`、`data_loader.py`、`utils/timefeatures.py` 和 MIT 许可证。未引入模型或训练答案。见 [作者仓库固定版本](https://github.com/thuml/iTransformer/tree/c2426e68ca13f74aaec08045c5c724d8ad328124)。 |

表中的材料路径均相对于 `examples/itransformer_traffic/`。可用 PowerShell 的 `Get-FileHash -Algorithm SHA256 文件名` 检查下载内容。

Git 仓库不包含约 136 MB 的 Traffic 文件。运行真实批次验收或全项目测试前，请从[作者的单文件下载入口](https://huggingface.co/datasets/thuml/Time-Series-Library/resolve/main/traffic/traffic.csv?download=true)取得 CSV，保存到 `examples/itransformer_traffic/materials/traffic.csv`，并核对上表中的 SHA-256。加载器版本与许可见[材料说明](examples/itransformer_traffic/materials/SOURCES.md)。

## 模块怎样交接

| 模块 | 接收 | 返回 | 实现状态 |
| --- | --- | --- | --- |
| 任务输入检查 | JSON 任务卡及三个本地路径 | 校验后的任务对象，或按字段列出的缺失、不可读和设置问题 | `task_input.load_task` 已实现 |
| 数据加载和批次检查 | 任务对象；用作者接口 `data_provider(args, "train")` 取得数据集和加载器 | 一个批次的形状、历史对齐和有限性检查结果 | `train_batch.inspect_training_batch` 已实现 |
| 流程控制 | 输入检查结果、批次检查结果 | 含任务编号、阶段、状态、问题或批次摘要的记录 | `check_task.check` 已实现 |
| 论文分析与代码生成 | 论文、目标实验、已确认的设置 | 带原文出处和待确认项的实验规格，再按规格生成可运行工程 | 下一步拟接入 |
| 执行与实验验证 | 生成工程、数据、冻结的配置和预算 | 退出状态、日志、预测与真值、指标及产物路径，由控制程序决定推进或恢复 | 下一步拟接入 |

预检失败时不导入训练依赖。输入缺失或超出范围返回退出码 2，对应 `waiting_for_input` 或 `invalid_task`。加载器异常或窗口不匹配返回 1，对应 `batch_check_failed`。检查通过返回 0。模型调用数在本阶段固定为 0，入口本身没有连接模型服务。

## 两人怎样验收

1. **给定完整示例，运行检查命令。** 确认 `split=train`，输入的三个维度依次是批次、时间、变量。小批次大小 2、随机种子 0 都是本次联调设置。作者加载器按时间切分、只用训练段拟合标准化参数，再从训练窗口抽样。
2. **检查标签的时间含义。** `label_shape` 的时间长度应为 144。程序逐元素核对标签前 48 步与输入末 48 步，并核对它们的时间特征。只有后 96 步是预测目标，记录在 `forecast_target_shape` 中。
3. **给定缺文件的任务，运行同一入口。** 自动测试使用临时任务卡指向不存在的数据文件，检查程序在 `input_check` 阶段点名 `data_path`。测试还覆盖旧版任务卡的空路径，以及把预测长度改为 192 的情形。

本次实测使用完整 CSV。训练段共有 12,089 个可用窗口，本次读取其中一个批次。可直接查看[真实训练批次记录](evidence/first_train_batch.json)和[缺数据记录](evidence/missing_data.json)，也可在队友的环境重新运行上面的命令核对。

## 第二步　论文分析、生成和实际训练

从本目录执行下列命令。第一条通过已登录的 Codex CLI 发送任务规格与公开论文选页，生成实验规格，在独立复核通过后生成 PyTorch 模型。第二条在训练前检查论文的关键机制，随后进行训练。第三条从预测和按时间索引保存的真值独立重算 MSE。新实验使用新的运行目录，便于保留每次生成和训练记录。

```powershell
python run_experiment.py generate --card examples/itransformer_traffic/task.json --config examples/itransformer_traffic/cpu_first_run.json --run runs/my_traffic96
python run_experiment.py train --card examples/itransformer_traffic/task.json --run runs/my_traffic96
python verify_run.py --out runs/my_traffic96/fit --card examples/itransformer_traffic/task.json --report runs/my_traffic96/verification.json
```

准备生成环境需要已登录的 `codex` CLI 和 `pypdf`，训练与复核使用项目的 Python 依赖。两类依赖位于同一解释器时可用 `run_experiment.py all` 一次接通生成与运行。复用已生成模型时，可直接用 `experiment_runner.py --card ... --model ... --config ... --out 新目录` 从头训练。模型默认服务的账单金额取决于订阅或提供商，CLI 用量和实际可获得的金额分字段记录。

本次选择 CPU 首轮配置。模型宽度 32、两层两头、前馈宽度 64，使用 Adam 和均方误差训练 10 轮。每轮覆盖所有训练窗口，每个窗口随机抽取 172 个变量。每轮验证均用全部变量，按验证 MSE 选取检查点，冻结后在全部测试窗口及 862 个变量上计算标准化尺度的 MSE。固定种子、全部配置、生成源码、检查点和日志均保存在同一运行目录。

## iTransformer 方法核查与定向修复

新建运行默认使用 `--protocol reviewed`。独立复核者需要对照论文、任务卡、冻结配置，回答关于变量注意力、编码器和预测头、归一化、预测目标、本地实验设置的五个问题。程序核对引文是否出现在指定来源。需要改动时，保留初稿，只修订被指出的条目，再复核整份规格。依据不足、仍有冲突时，记录原因并停在规格阶段。

模型生成后，检查程序先读一个真实训练窗口，再用小张量检验变量之间的缩放注意力、两处残差的归一化顺序、传感器换序、样本独立性、传感器之间的作用和历史窗口归一化的还原。明确失败才会触发定向修复，最多两次，每次都重新跑全部检查；证据不足的候选留给人工复核。候选代码和对应结果在运行目录的 `quality/candidate_*/`，每次模型调用在 `calls/`。历史运行按原来的协议继续。

只检查生成物时，可以执行下面两条命令中的第一条。退出码 0 表示通过，2 表示未放行，系统或依赖出错会报告错误。进一步修复一个已诊断的失败时执行第二条，再重新检查。完整 `train` 或 `all` 会自动走完这一过程。生成环境和 PyTorch 环境分开时，将 `--python` 设为 PyTorch 解释器路径。

```powershell
python run_experiment.py check --card examples/itransformer_traffic/task.json --run runs/my_traffic96
python run_experiment.py repair --card examples/itransformer_traffic/task.json --run runs/my_traffic96
```

用 `--protocol baseline` 新建原流程对照。执行 `python compare_method_checks.py` 可重跑已知样例。独立生成对照、匿名评审规则及训练对象的选择见[实验方案](evidence/quality_study/PROTOCOL.md)，实际得分、修复案例及局限见[实验报告](evidence/quality_study/RESULT.md)。
