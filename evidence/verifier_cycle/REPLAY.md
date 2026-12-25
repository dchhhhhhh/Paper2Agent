# 怎样从 GitHub 检查本轮实验

同学可以从项目分支下载整个仓库。以下 PowerShell 命令从仓库根目录运行。原环境为 Windows、Python 3.12.5、PyTorch 2.5.1 CPU、NumPy 2.1.2。完整项目依赖见 [requirements.txt](../../requirements.txt)。这些核对和重放只需本地文件，不请求模型服务，不需要论文 PDF 或任何训练数据。

## 只核对归档

```powershell
git clone --single-branch --branch feature/traffic96-end-to-end https://github.com/dchhhhhhh/Paper2Agent.git
Set-Location Paper2Agent
python -m pip install -r requirements.txt
python -B -X utf8 -m evidence.verifier_cycle.replay
python -B -X utf8 -m evidence.verifier_cycle.consensus
python -B -X utf8 -m evidence.reference_scope.audit
python -B -X utf8 -m evidence.auto_scope.audit
```

已经有此分支及依赖时，直接从第四行开始。第一条复核命令读取所有观测，再次计算哪些单错实现满足配对证据、哪个候选按规则入选。它还核对原始留出提交、每轮补丁、程序摘要及 [MATRIX.md](MATRIX.md)。后续三条分别检查表决、给定问题的证据来源对照、让 Agent 自己选问题的实验。原始论文和完整请求留在生成机器，仓库提供生成规则、记录摘要和可运行的生成产物。仅靠下载的哈希不能证明服务端发生了独立调用。

## 复查为什么一个版本被保留

```powershell
python -B -X utf8 -m evidence.verifier_cycle.assess --task simvp
python -B -X utf8 -m evidence.verifier_cycle.assess --task simvp --attempts 1
python -B -X utf8 -m evidence.verifier_cycle.assess --task simvp --attempts 2
python -B -X utf8 -m evidence.verifier_cycle.assess --task tdgnn
python -B -X utf8 -m evidence.verifier_cycle.diagnostics
```

选择时只读四组开发观测。目录 `holdout` 是上一次研究公开的样本，已转入回归。此次真正留出的是 `blind_a` 和 `blind_b`。统计中的 `previous` 和 `updated` 各含三份初稿，`previous_choice` 和 `choice` 各含一份入选程序。修订不替换初稿。核对 [sealed.json](sealed.json) 的 `decision` 字段。若是 `manual_review`，该候选只能用于研究，还不能独立决定进入训练。

## 重新执行程序

已在同一台机器上复跑全部本轮程序。SimVP 283 次、TDGNN-w 189 次，合计 472 次。重新生成的 66 份原始结果文件与原文件逐字节一致。新旧程序的各项判定、测量文字与数值均相同。两个任务各三组样本自检也分别与归档一致。参见[比较记录](repetition.json)。本次使用全量重放命令。

```powershell
python -B -X utf8 -m evidence.verifier_cycle.replay --all-programs --out ../cycle-all-repeat --jobs 3
```

重放执行已固定的验证程序，没有重新请求模型生成程序。测量可重复不代表换一份生成代码也能通过，三次生成的表现应另看[主实验](README.md)。

运行会执行仓库中已经审查过的生成代码。请先核对来源并使用合适的隔离环境。代码过滤和进程隔离都有局限。每条命令选择不同的空闲路径，避免覆盖上次实验。资源紧张时可将 `--jobs` 调低。

```powershell
python -B -X utf8 -m evidence.verifier_cycle.replay --out ../cycle-check --jobs 3
python -B -X utf8 -m evidence.verifier_cycle.replay --task simvp --all-programs --out ../cycle-all-video --jobs 3
python -B -X utf8 -m evidence.verifier_cycle.replay --task tdgnn --all-programs --out ../cycle-all-graph --jobs 3
```

第一条命令重跑两份入选程序及本轮样本自检。后两条按论文重跑本轮所有新增测量，包括旧验证程序在本轮新样本上的测量。旧程序在旧样本上的已有记录只复核摘要和判分，若要重跑可按[上轮说明](../verification_upgrade/REPLAY.md)操作。

每个目标目录里的 `comparison.json` 分开记录三种差异。判定差异涵盖通过、失败、待核、配对项和外部运行异常。记录差异包括测量数字和描述文字。样本自检差异比较按三组种子生成的数值证据。不同平台上仅测量末位变化也可能改变原始记录。相同程序的再执行不计入新增样本。

## 从一个单元格追到一次观测

1. 在[逐例表](MATRIX.md)找到对应论文、面板和编号。每个表上方都有各版本的记录链接。
2. 打开原始 JSON，在 `rows` 下阅读该编号的 `checks`。将同一份程序对首个正确母版的同名检查作为对照。某一项形成配对时，整份母版也可能还有其他待核项目。
3. 新样本在 [products](products) 内按论文、面板、版本存储。`subjects.py` 给出实际变动，`judge.json` 给出独立复核理由，`quality.json` 给出三个种子的测量与采纳决定。在 [summary.json](summary.json) 中查看 `version`，避免把被替换的初版算入结果。
