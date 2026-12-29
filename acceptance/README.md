# 在第二台电脑验收独立 CPU 复现包

请在 [Issue #4](https://github.com/dchhhhhhh/Paper2Agent/issues/4) 交回 `dkd-receipt.zip`、`traffic96-receipt.zip` 和本机复算记录。收到回执后，仓库维护者按[统一评价说明](../evidence/course/README.md)核对。验收同学只需完成本页操作，无需运行外评模型。

这次检查同学能否脱离主仓库，使用已经生成的代码重新训练、测试并独立复算。先做 DKD，接着做 Traffic。两个包都固定自 [5db37ed](https://github.com/dchhhhhhh/Paper2Agent/commit/5db37ede231b8b93ab01c3610376b4a0305227de) 的导出程序和[两次在线修复任务](../evidence/p0_live/README.md)。无需模型账号、显卡或原仓库。每个 ZIP 解压到独立空目录，材料另外准备。

| 下载 | 训练范围 | ZIP 的 SHA-256 |
| --- | --- | --- |
| [dkd-cpu.zip](dkd-cpu.zip) | ResNet32×4 教师、ResNet8×4 学生，1 轮 | `c9791b7e7c9715fb0db197e8b5f001332e8c7fa53d58de4580b18c51b8e299e8` |
| [traffic96-cpu.zip](traffic96-cpu.zip) | 过去 96 步预测未来 96 步，宽度 32，10 轮 | `6dd2817537fe39552caf976119383b008bf04830b5d803ea09f0e4e6f29df499` |

## 1. 准备材料

新建一个短路径工作目录，以下命令均从此处开始。将两份 ZIP 和 [collect.py](collect.py) 放在这里，另建下面两个材料目录。各包 README 列出了逐文件 SHA-256。遇到版本不符请记录缺失项和实测指纹，勿跳过检查。

- `materials/dkd/` 放 [DKD v2](https://arxiv.org/pdf/2203.08679v2) 改名的 `paper.pdf`、[CIFAR-100 Python 版](https://www.cs.toronto.edu/~kriz/cifar-100-python.tar.gz) 解压出的 `train` 和 `test` 两个无扩展名文件，以及[教师包](https://github.com/megvii-research/mdistiller/releases/download/checkpoints/cifar_teachers.tar) 中 **resnet32x4_vanilla** 目录的 `ckpt_epoch_240.pth`。
- `materials/traffic96/` 放 [iTransformer v4](https://arxiv.org/pdf/2310.06625v4) 改名的 `paper.pdf` 和 [traffic.csv](https://huggingface.co/datasets/thuml/Time-Series-Library/resolve/main/traffic/traffic.csv)。只读原文件，避免用表格软件另存。安装环境、复制材料后为训练至少留 3 GB 空间。

## 2. Windows PowerShell 与 64 位 Python 3.12

```powershell
Get-FileHash dkd-cpu.zip,traffic96-cpu.zip -Algorithm SHA256
# 与表中两项一致后继续
Expand-Archive -LiteralPath dkd-cpu.zip -DestinationPath dkd
Expand-Archive -LiteralPath traffic96-cpu.zip -DestinationPath traffic96
py -3.12 -m venv .venv
$py = (Resolve-Path .venv/Scripts/python.exe).Path
& $py -m pip install torch==2.5.1 --index-url https://download.pytorch.org/whl/cpu
& $py -m pip install -r dkd/requirements.txt
& $py -m pip check
```

## 3. 每项单独执行

先设置 `$case = 'dkd'`。完成并交回后，改成 `$case = 'traffic96'` 再执行同一段。使用同一个 PowerShell 窗口。如果重开窗口，先回工作目录并重新设置 `$py` 与 `$case`。

```powershell
$case = 'dkd'
$entry = "./$case/reproduce.py"
& $py $entry inspect
if ($LASTEXITCODE) { throw 'inspect failed' }
& $py $entry stage --materials "./materials/$case"
if ($LASTEXITCODE) { throw 'stage failed' }
& $py $entry check
if ($LASTEXITCODE) { throw 'check failed' }
& $py $entry train
if ($LASTEXITCODE) { throw 'train failed' }
& $py $entry audit
if ($LASTEXITCODE) { throw 'audit failed' }
& $py ./collect.py $case
```

首次检查预期为 `eligible`，训练结束为 `completed`，复算应显示 `verified`。DKD 可再执行 train 从最近有效断点继续。窄版 Traffic 中断后保留旧记录，重新训练。已经完成的任务只需 audit。原包的 `record/` 和 `report.md` 是历史证据，本次只交 `replay/independent/` 中的新结果。

## 4. 交回与判定

- DKD 应有 50,000 张训练图、782 次更新、10,000 张测试图。按正确张数除以 10,000 再乘 100 核对 Top-1。源任务为 1,784 张正确，17.84%。
- Traffic 检查 10 轮、验证集选模、3,413 × 96 × 862 个测试元素。按 result.json 中 audit.test_sse 除以 audit.test_elements 核对标准化 MSE。源任务为 0.4880739101。
- 首先核对同机 reported、value 与 audit。跨 CPU 有差异请如实填写绝对差、环境和复算状态，勿改配置追分。这两项是交付验收，不能替代论文规模对照。

[collect.py](collect.py) 只收集本次任务的轻量文件并重查指标关系。成功后检查 ZIP 是否含个人路径或隐私，确认后在 Issue 回复并上传。手动收集时保留 `task.json`、`artifacts/` 下的 inputs、spec、r0 源码及判定、permit 和 result，另附 DKD 的 training/cpu 或 Traffic 当前 attempt 的 JSON 与 JSONL 训练记录。提供系统、CPU、Python、PyTorch 版本、耗时、audit 最后一行。请在本机保留权重和数组，不上传数据、论文、权重、令牌、预测或整个工作目录。

若失败，先保存失败阶段、执行命令、去除个人路径后的错误、相关文件名与指纹，以及是否能恢复。缺材料也要反馈。提交实际失败记录即可，不要使用原包历史分数补交。
