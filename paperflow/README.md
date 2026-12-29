# Paper2Agent 本地复现工作流

## 还没列出问题时，先看论文哪些位置

任务材料核对通过后，点任务标题旁的“初读论文”。在页面中按原文顺序查看最多 15 个窗口，点击页码核对 PDF。这个入口无需提取草稿、模型服务或训练许可。原来的“核对上下文”用于检查已经提取的具体引文，两种用途独立。

默认分章等距浏览。需要看定义与公式时，可以切换到“公式与细节”。同一篇中的短语可能跨窗口，或落在未选的段落中。全文择段模型在英文问答语料中有用，在四篇课程论文上过于偏向实验设置，不能代替完整的方法阅读。[方法与计分口径](../evidence/accuracy/retrieval/FIRST_READ.md)

需要补读方法时，切换到“方法优先”，在阅读位置中找“新增”。每篇的总词数上限取自默认方式，两个目录都读会额外增加阅读量。核对训练和评测设置时请回到分章等距或完整 PDF。[四篇论文的选段对照](../evidence/accuracy/retrieval/FOCUS_RESULTS.md)

也可以离线浏览其他带文字层的英文 PDF。命令只在本地读取，输出文件包含所选的原文，请另选未使用的文件名。可将示例的路径换成本机 PDF。此入口只生成阅读目录，不自动新增可训练任务。

```powershell
python -B -X utf8 -m paperflow.quality.reading_list --pdf examples/reproducebench/dkd/materials/paper.pdf --view spread --out ../dkd-reading.json
```

`--view` 支持分章等距 `spread`、方法优先 `mechanism`、公式与细节 `detail`、全文等距 `uniform`、在分章区间内择段 `within`、全文择段 `learned` 与限制总词数的 `limited`。后三项读取仓库内冻结的 26 个参数。输出含页码、该页从零起算的规范化词偏移、PDF 指纹和选段原文。方法优先模式的 `added` 指该段起点未出现在分章等距的目录里。

## 用浏览器演示

从仓库根目录运行 `python -m pip install -r requirements-web.txt` 和 `python -m paperflow.web`，打开 [127.0.0.1:8765](http://127.0.0.1:8765)。可用 `--root` 指向已有本地任务目录。服务仅监听回环地址。关闭浏览器不会取消后台任务。停止服务前建议等当前 CPU 任务完成。

1. 在“新建复现任务”中选择实验。沿用任务卡的论文，也可以上传相同版本的 PDF。缺失的 CSV、训练文件、测试文件和教师权重可在缺失页逐个补齐，核对指纹后才安装到已有任务卡的材料位置。不会覆盖已有文件。
2. 在“论文机制”中从页码跳到原文，点“核对上下文”看本页的引文、前后文和检索记录。点“查看对应实现”到代码行。复审只覆盖所选接口，程序核对引用位置，语义审核仍可能有误。
   展开“逐题查看检索到的原文”，可以在核心机制、输入输出、损失、训练设置、评测五个问题之间切换，核对每个候选的页码和原文片段。关键词顺序由本机计算。论文、问题和模型指纹都匹配时，还能切换冻结的重排结果。所有片段均从任务本地的 PDF 读取，排序结果不能改变实验准入。
3. 在普通任务上点“建立错误对照”。先看错误证据，再点击“自动修复并复测”，可下载源码与差异。训练需在复测通过后点“开始 CPU 训练”并确认。“训练与测试”按实测更新进度。点击“运行记录”查看本次调用、前后代码和产物。导出的 Markdown 报告明确标注来源和实验范围。

运行新增自动化测试可用 `python -m pip install httpx` 后执行 `python -m unittest discover -s tests -p "test_paperflow*.py"`。

任务以一个独立目录保存。默认位置为仓库内已忽略的 `.paperflow/`。一份任务只对应一篇论文、一个实验配置和一条运行记录。扩展实验的 Git 归档含审核后的代码、轻量记录、分类预测类别和分窗口误差。原始提示、模型响应、原始数据、完整训练权重和大型预测数组留在本机。

## 复查历史错误和分组结果

侧边栏“质量对照实验”展示[五组证据](../evidence/accuracy/README.md)。默认读取 Git 存档。可以在 `python -m paperflow.web` 后加 `--studies ../study`，读取另一目录的本机实验进度。这个选项不会启动训练。

预测页面分别展示原始的模型对照、组合预测和单独拟合最后一层的效果。分类页面把第 5 轮中间结果、第 20 轮主比较与相同起点追加训练的结果分开。补充实验只在关联的冻结文件、预测结果和配对计数齐全后才显示测试成绩。

**只跑一次较宽的 Traffic 模型**　已有通过训练前检查的任务时，执行 `python -m paperflow.quality.traffic_single --base .paperflow/traffic-study --out ../traffic-256`，把 `traffic-study` 换成本机任务名。它先为宽度 256 重新检查准入，再训练一条 10 轮 CPU 轨迹并复算测试误差。[示例、数据准备和恢复方法](../evidence/accuracy/traffic/SINGLE.md)。

**只跑一条 DKD 训练路线**　已有完成单轮训练和复算的任务时，执行 `python -m paperflow.quality.dkd_student --base .paperflow/dkd-study --out ../long-student --endpoint 24`。它会恢复优化器与随机数状态，在指定轮次交付学生权重、分类结果和重放记录。[20、24、48 轮的路径及独立复核](../evidence/accuracy/dkd/STUDENT.md)。

**训练到 60 轮**　执行 `python -m paperflow.quality.dkd_sixty --base .paperflow/dkd-study --out ../student-60 --arm long`。末 12 轮线性降低学习率，分别交付原始学生和训练集调整分类层后的学生。请预留 CPU 时间，使用独立的输出目录。[恢复方法](../evidence/accuracy/dkd/SIXTY_STUDENT.md) · [单次及双次推理比较](../evidence/accuracy/dkd/LENGTH_RESULTS.md)

对已有任务执行 `python -m paperflow diagnose traffic-study --isolate`，可以逐版本只读复查反向梯度、可疑参数和原检查定位的机制。可用 `--out ../diagnosis.json` 导出到任务根目录外尚不存在的文件。这项补充诊断保留原有训练许可。

**输出有很多维，担心梯度在投影时被抵消**　执行 `python -m paperflow diagnose traffic-study --directions --out ../directions.json`。换成你的任务名即可。若任务存储在其他目录，把 `--root 任务目录` 写在 `diagnose` 前。该选项独立运行，不能同时指定其他诊断选项。

如果两次输入的前向数值都很小，且定向复查仍待核，程序会对已有读数[换单位复核](../evidence/accuracy/transfer/UNITS_RESULTS.md)。出现“换单位后两个输入均指向”时，可在报告里查 `response.units` 里的位置、换算倍数和两次投票。此时原状态仍为待核。应先查论文是否有意在该处停止梯度，再判断是否要改代码。

如果原始方向检查或换算只提出一个坐标，再用[七档步长](../evidence/accuracy/transfer/SHAPE_RESULTS.md)观察完整输出向量。两组输入都支持局部平滑时，保留该线索。否则显示“完整输出的局部变化不稳定”，不据此改代码。报告版本 `response-2` 的 `response.measurements` 保存原始判定，`response.shape` 记录复查的坐标、每次步长及最终选择。该字段为空表示没有进入单点复核。多个候选不适用这项检查。

程序先核对输入和源码来自当前任务，再用两组输入检查每个版本。只有在两组都指向同一个坐标、初次证据仍不足时，才尝试按输出的局部变化选择复查方向。输出记录包含原流程决定、初检、另取随机方向和按响应方向复查的读数。若多个位置同时失配超出范围，请另用 `--sites`。没有测出失配时，仍需回到论文核对注意力轴、损失函数或评价目标。此检查不修改已有任务、训练损失和许可。[方向实验的条件和限制](../evidence/accuracy/transfer/RESPONSE.md)

若整体验证出现待核，可用 `python -m paperflow diagnose traffic-study --supplement` 进行相同复查，并对有定位线索的情况追加[弱信号局部测量](../evidence/accuracy/transfer/LOCAL_RESULTS.md)。只有两个输入、候选位置和其他张量都提供一致证据才报告新位置。该命令只读，输出保留原判断，不会批准训练。

加深检查可以执行 `python -m paperflow diagnose traffic-study --sweep`。该选项包括前述复查和[同等测量次数下的梯度引导](../evidence/accuracy/transfer/ALIGNMENT_RESULTS.md)。对尚未定位的版本，即使整组测量通过，也会[分别检查各张量](../evidence/accuracy/transfer/SWEEP.md)。这会增加前向计算。已确认位置时跳过扫描。最多报告 4 个同时确认的张量，超过时保留线索供人工核对。查看[八个历史版本的复核记录](../evidence/accuracy/diagnosis-v4/README.md)。

怀疑部分训练信号被截断时，执行 `python -m paperflow diagnose traffic-study --zeros`。它先完成上面的检查，再只扰动自动微分报告为零的坐标。两个输入独立确认位置后才追加失配证据。若未发现新问题，仍须查看已有结论和原文公式。[四个已有任务的实测结果](../evidence/accuracy/diagnosis-v5/README.md)展示了何时能缩小检查范围，何时仍需其他测量。

## 只跑一条经过对照的训练路线

以下命令从工作台已有任务继续。把两个任务名换成自己的。Traffic 任务须通过训练前检查，DKD 任务须已完成并核对一轮训练。输出指定为独立空目录或相同任务的已有长程目录。两条路线都需要本机数据，训练可能持续数小时。

```powershell
python -B -X utf8 -m paperflow.quality.traffic_refine --base .paperflow/traffic-study --out ../traffic-256

$base = '.paperflow/dkd-study'
$out = '../long-student'
$n = 24
python -B -X utf8 -m paperflow.quality.dkd_student --base $base --out $out --endpoint $n --weights raw
python -B -X utf8 -m paperflow.quality.student_adjust --base $base --out $out --endpoint $n --action fit
python -B -X utf8 -m paperflow.quality.student_adjust --base $base --out $out --endpoint $n --action score
```

Traffic 单模型的误差在 `refinement/verified.json`。DKD 原始学生在 `student-24-raw`，可选的分类层调整写到 `student-24-adjusted`。两个目录都保留 `verified.json`，其中 `original.top1` 是单视图分类准确率，`two_views.top1` 多做一次翻转图推理。原命令默认使用平均学生，故这里显式指定 `--weights raw`。查看[为什么分开比较](../evidence/accuracy/dkd/RAW_RESULTS.md)与[何时调整分类层](../evidence/accuracy/dkd/ADJUST_RESULTS.md)。

## 核对材料与规格

请在仓库根目录执行。先按[项目说明](../README.md)准备对应材料。Python 3.12 和 [requirements.txt](../requirements.txt) 是 CPU 环境基础。按选定论文核对 PDF、任务卡、接口、加载器或教师权重、数据集、配置和独立验证程序。已有项目材料以 [releases.json](releases.json) 为准。论文可用 `--paper 路径` 指定同版本的文件。

```powershell
python -m paperflow new itransformer --name traffic-study
python -m paperflow new dkd --name dkd-study
python -m paperflow status traffic-study
python -m paperflow prepare traffic-study
```

- 默认 `reviewed` 会重读全文，将已有模型提取的五条机制逐项定位。每条有稳定标识、PDF 页码、原文短语、可核验主张、反例和对应独立检查名称。页码匹配仅说明短语存在。
- `--mode live` 使用已登录的 Codex CLI，按已发布验证器的五个主题，从论文全文重新提取，再由另一个无工具上下文复审。模型只能看到论文、实验与接口，复审时另有本次提取草稿。独立检查名称、验证器代码、参考成绩、数据、教师权重均不提供给模型。CPU 选择由程序另存。复审出现未决冲突时停止。
- 例子 `python -m paperflow new dkd --mode live --name dkd-read`。证明复审中断可恢复时，可在草稿存盘后终止进程，再执行 `python -m paperflow prepare dkd-read`。已有草稿会按指纹复用。首轮缺数据停在输入阶段，补齐后也用同一条恢复命令。
- 任务目录内 `task.json`、`artifacts/inputs.json`、`artifacts/spec.json` 依次保存状态和事件、材料指纹、论文要求与本机设置。训练与测试只能使用通过后续检查的单一源码版本。两篇论文分别只支持宽度 32 的 Traffic-96 和单轮 DKD，完整论文规模需另行审核。

## 实际检查、定向修复与训练

```powershell
python -m paperflow run traffic-study
python -m paperflow challenge traffic-study --name axis-demo
python -m paperflow run axis-demo --first-check
python -m paperflow run axis-demo
python -m paperflow run axis-demo --train
python -m paperflow audit axis-demo
```

1. 第一次运行普通任务时，程序按规格定位论文页，编译张量计算图。在线模式由模型选择运算和连接顺序。离线模式复用已保存的模型输出，仍然实际运行检查。两个模式共用审核过的模型骨架、算子词表、数据和训练器。iTransformer 生成注意力、编码块和预测流程，DKD 生成完整双分量损失，教师和学生网络沿用以前生成并审核的实现。
2. `challenge` 仅用于对照实验。在新目录复制通过检查的规格与计算图，交换注意力轴或切断 NCKD 梯度，不改原任务。普通任务不注入错误。也可新建任务时指定 `--fault`，从提取开始演练。线上模型看不到注入标记、代码、分数、日志和验证器。修复只把公开论文选段与相关部件的计算接口交给另一次模型调用。离线模式则替换为已审核的部件，二者在记录中分开标明。
3. `--first-check` 便于在有证据的错误处暂停。普通 `run` 最多修复两次，每次重跑实际小批次及全部独立检查。候选、改动、判定分别见 `r0.py`、`r1.diff`、`r0.checks.json` 和 `r1.checks.json`。梯度断开会令部分后续探针失去观测，只有两组检查证实同一错误才能尝试修复。全项复测通过才写入 `permit.json`。证据不足或检查器故障不能触发训练。
4. 默认停在可训练。明确加 `--train` 后可一条命令从已保存的规格运行到训练与测试。DKD 可从上个有效批次断点续跑。窄版 Traffic 没有保存优化器，训练中断后保留原日志，在新尝试目录重新训练。评分时从预测独立重算，Traffic 从原 CSV 重建真值，DKD 从学生权重重放测试。复跑审计用 `audit`。这只验证本轮范围，与课程正式评测分开。

两个任务都支持上面的命令。把 `traffic-study` 和 `axis-demo` 分别换成 `dkd-study` 和 `grad-demo` 即可演练梯度错误。在线生成需要已登录的 Codex CLI。默认离线检查无网络依赖。模型输出是受限的算子图，不能上传任意 Python 执行。子进程用于隔离运行状态和限制时长，未提供操作系统级恶意代码沙箱。

## 给组员独立复核

新增的[局部梯度实验与两次在线修复](../evidence/accuracy/paths/README.md)可在普通任务通过后复现。执行 `python -m paperflow challenge traffic-study --variant gradient --name gradient-demo`，随后运行 `python -m paperflow run gradient-demo --first-check` 查看首次检查，再用 `python -m paperflow run gradient-demo` 修复并复测。在工作台的“建立错误对照”中也可以选择梯度错例。

任务通过训练前复核后，可在网页下载“复现包”，或执行 `python -m paperflow export axis-demo --out ../axis-demo.zip`。如需在本机另存含本次训练权重的包，训练结束后加 `--weights`。包内包含当前实现、输入文件指纹、实验配置、独立检查、训练与复算程序、各版证据及轻量日志。无模型密钥或原始调用记录，不包含外部 PDF、数据集、教师权重和大型预测数组。

解压并进入包内目录。执行 `python reproduce.py inspect` 核对清单。按 README 准备材料，`python reproduce.py stage --materials 材料文件夹` 只接受与清单一致的文件。运行 `python reproduce.py check` 真实复测，`python reproduce.py train` 训练，`python reproduce.py audit` 独立复算。原报告存放在 `record` 与 `report.md`，新任务单独保存在 `replay`。
