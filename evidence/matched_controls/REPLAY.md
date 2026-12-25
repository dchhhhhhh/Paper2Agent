# 从仓库检查或重放双对照实验

## 只用 Python 核对新样本

从仓库根目录运行 `python -B -X utf8 -m evidence.matched_controls.sensitivity`。这条命令只用标准库，读取原始 JSON，独立核对每个错例的普通、双对照和严格计分，并[分别去掉共用同一正确对照的错例](SENSITIVITY.md)。它不会执行模型生成的程序。

## 准备完整环境

开发和评测使用 Windows x64、Python 3.12.5、PyTorch 2.5.1 CPU、NumPy 2.1.2。下列命令从仓库根目录运行。已在该分支且环境可用时可跳过准备步骤。

```powershell
git clone --single-branch --branch feature/traffic96-end-to-end https://github.com/dchhhhhhh/Paper2Agent.git
Set-Location Paper2Agent
python -m pip install -r requirements.txt
```

## 先看候选是怎么选出来的

```powershell
python -B -X utf8 -m evidence.matched_controls.results rank
python -B -X utf8 -m evidence.matched_controls.results check
python -B -X utf8 -m evidence.matched_controls.audit
python -B -X utf8 -m evidence.matched_controls.compatibility
python -B -X utf8 -m evidence.matched_controls.conditions
python -B -X utf8 -m evidence.matched_controls.matrix
python -B -X utf8 -m evidence.matched_controls.support
python -B -X utf8 -m evidence.matched_controls.confirmation
```

前两条只从保存的检查记录还原开发排序、历史退回条件和新组成绩。第三条还核对程序指纹、补丁和模型回执。第四至七条复查旧程序兼容性、补充种子、逐例表、证据分级与原始观测的对应关系。解释等级由报告撰写者判读，自动核对只保证引用存在且符合预先规定的计分前提。最后一条核对[完整重放回执](repetition.json)与归档中的原文件。

从仓库可复算成绩并核对留存材料的相互关系。服务器日志、原始论文和完整请求保存在生成机器上。公开的指纹不能单独证明模型供应商的调用过程。实际重建新一轮生成需要独立的材料路径、模型连接和新输出目录。

## 在本地真正执行冻结的程序

这里不需要模型服务、论文 PDF、视频数据集或图数据集。程序使用已经归档的微型实现。会执行由模型生成并经审查的 Python 代码，应先信任并核对所用提交，在合适的独立环境中执行。[运行前检查与边界](EXECUTION.md)说明额外的记录复制限制。建议先按需运行一条命令。

```powershell
python -B -X utf8 -m evidence.matched_controls.replay ../matched-test-repeat --jobs 2
python -B -X utf8 -m evidence.matched_controls.replay ../matched-full-repeat --jobs 3 --full
```

第一条执行两个任务的新样本，并对每个样本重启进程再确认。第二条还会执行全部新候选的七例开发比较和第一名的历史回归。两条命令均保留上轮已冻结程序的历史参考记录。旧程序的独立完整回放见[前一轮说明](../retained_checks/README.md)。

每次重放选一个新路径。输出子目录 `run` 和 `confirm` 存原始结果，`comparison.json` 分开记录字节一致性、状态和明细。历史调用记录与训练模型不参与执行。每个进程内只用一个 PyTorch 线程，资源紧张时可以将并发数降到 1。不同平台的浮点数或文字可能略有差异，若历史记录指纹发生改变，完整模式会停止并要求核查差异。

## 本次独立重放覆盖了什么

在同一台机器的独立输出目录中执行上面的完整模式，得到以下记录。每条代表一个验证程序在一个实现上的一次执行。相同实现的重复测量只用于检验稳定性。

| 环节 | 记录数 | 输出文件数 |
| --- | ---: | ---: |
| SimVP 三份候选分别执行七个开发样本 | 21 | 3 |
| SimVP 第一名执行其余六组历史样本 | 44 | 6 |
| SimVP 新旧程序和 TDGNN-w 原程序各执行七个新样本 | 21 | 3 |
| 上一行的每个实现再分别启动独立进程 | 21 | 3 |
| 合计 | 107 | 15 |

15 份 JSON 与原文件逐字节一致。状态、明细和汇总均无变化。仓库保存每份原始文件和重放指纹，不重复存放相同输出。回执检查本身不执行重放。若已运行 `--full`，可将本机重新得到的内容与这次回执逐项比较。

```powershell
python -B -X utf8 -m evidence.matched_controls.confirmation --compare ../matched-full-repeat
```

## 复查旧程序兼容性和新样本的数值自检

```powershell
python -B -X utf8 -m evidence.matched_controls.compatibility --record ../matched-compat-check
python -B -X utf8 -m evidence.matched_controls.conditions --record ../matched-seeds.json
```

第一条将使用记录复制的旧程序在同一组七例上运行，并与原有状态及完整明细逐条对比。第二条将调用样本生成者提供的数值探针，使用八个补充种子。两项都不会影响候选排序。
