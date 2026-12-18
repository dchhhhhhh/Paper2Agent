# 本地复核与重放

以下命令在仓库根目录运行。记录环境为 Python 3.12、PyTorch 2.5.1+cpu 和 NumPy 2.1.2。依赖见 [requirements.txt](../../requirements.txt)。只复核统计或重放已经生成的验证程序时，无需模型账号、论文文件或训练数据。

## 先检查存档

```powershell
python -B -X utf8 -m unittest discover -s tests -p test_verifier_quality.py -q
```

测试按原始检查逐条重算配对证据、三轮统计和审核选择，并核对[逐例表](MATRIX.md)。[设计](inputs.json)、[样本](samples.json)、[计分程序](policy.json)和[运行数据](records.json)分别记录文件摘要。每次生成使用的原文、任务、接口和机制规格的摘要均需与前次对应轮相同。

## 重跑程序

输出目录必须是新路径。下面两条可任选，第一条重放两份入选程序的 44 次观测，第二条重放整轮新采集的 198 次观测。

```powershell
python -B -X utf8 -m evidence.verification_upgrade.replay --out ../work/replay_selected_01 --selected --jobs 3
python -B -X utf8 -m evidence.verification_upgrade.replay --out ../work/replay_all_01 --jobs 3
```

每个被测实现都在新进程中创建。执行器使用单线程 PyTorch，初始随机种子为 2701，单例上限 90 秒含启动，程序内部可再设种子。`--jobs` 支持 1 到 6。各次判定、逐项数值和失败原因保存在新目录的相应子目录中。`comparison.json` 列出状态或配对检查名发生变化的样本。比较不要求硬件差异下的浮点末位完全相同。复核具体数值时请对照对应的 JSON 文件。执行器依靠预先审过的源文件摘要限制运行范围，进程隔离仅用于随机状态和计时，请勿直接执行来历不明的代码。

完整对照共 264 次观测。60 次审核和 72 次留出覆盖新旧两版，旧回归的新版程序实跑 66 次。另 66 次旧版回归数据来自[上轮机制观测](../transfer_blind/run/observations.json)，可按[原版重放说明](../transfer_blind/REPLAY.md)独立重跑。读取时仅选 `mode=mechanisms`。

## 核对生成来源

[调用摘要](calls.json)包含六次独立会话的输入、输出与程序摘要。原始请求包含论文全文，仅在本机保留。已保留原始调用目录的研究者可将两份匹配的 PDF 放回 `examples/reproducebench/<任务名>/materials/paper.pdf`，安装 pypdf 6.21.4，并在项目根目录运行下条命令。该命令离线重建每个请求，逐字核查请求与模型回复，检查独立会话数量和落盘代码。

```powershell
python -B -X utf8 -m evidence.verification_upgrade.provenance --logs ../work/verification_upgrade_calls --out ../work/rechecked_calls_01.json
```

重新生成是独立的新实验，会通过项目已经配置的 CLI 调用模型。若要开展新实验，请使用新目录和未揭晓的另一批样本。当前结果使用的提示规则见 [verifier_design.py](../../verifier_design.py)，审核、排序和最多一次修订的条件见 [verifier_quality.py](../../verifier_quality.py) 与 [实验方案](PROTOCOL.md)。两题均在首批三份程序中找到合格候选，本轮没有触发追加修订。
