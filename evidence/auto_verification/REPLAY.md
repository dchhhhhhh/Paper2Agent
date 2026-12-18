# 如何复核自动生成验证程序的实验

## 离线重放

在仓库根目录运行，安装项目的 CPU 依赖。此步骤不调用模型，不读取论文、模型权重、Traffic CSV 或 CIFAR 数据。需要保留 Git 中的原始样本、任务描述和旧对照记录。

```powershell
python -B -X utf8 -m evidence.auto_verification.fixtures
python -B -X utf8 verification_trial.py --out ../work/my_verification_replay --jobs 2
python -B -X utf8 -m unittest discover -s tests -q
```

第一条命令重建历史样本摘要，验证 iTransformer 的归档记录并在 DKD 上重跑原有判据。需要重跑原 Traffic 数据检查时，准备项目原始材料后为该命令加上 `--rerun`。

第二条命令执行首轮冻结的程序。每份样本分别交给两个验证器，进程重置随机状态，使用新临时目录和单线程 PyTorch。每个进程的 90 秒上限包含 Python 启动。程序执行环境用于复现实验，不能作为运行任意不受信任代码的安全沙箱。输出目录必须是新路径。结果可在以下文件中查阅。

| 文件 | 作用 |
| --- | --- |
| [reviewed.json](reviewed.json) | 在第一次装载样本之前固定程序、规格、任务、协议和评分代码的 SHA-256 |
| [controls.json](controls.json) | 旧基线和已有人工验证器的判定，包含原始样本指纹 |
| [run/observations.json](run/observations.json) | 各个版本逐条检查的实测值、判定理由和异常 |
| [run/paired.json](run/paired.json) | 同名检查在母版通过、在错误版本失败的列表 |
| [run/summary.json](run/summary.json) | 通过、失败、待核以及配对证据统计 |

## 重新生成

这是一个独立的新实验。它不会替换第一轮程序，也不能预期得到相同源码。先按卡片准备论文 PDF。本次解析使用 pypdf 6.21.4。需要可用的项目 Codex CLI，下面的示例将把公开论文全文、接口、目标描述和本轮论文要求发给它，每篇共调用三次。不要将其他人的未公开材料擅自用于此步骤。

```powershell
$cardDir = "examples/reproducebench/dkd"
$work = "../work/next_dkd_verification"
python -B -X utf8 verification_planner.py --phase extract --card "$cardDir/task.json" --api "$cardDir/verification_api.json" --out "$work/extract" --calls "$work/calls"
python -B -X utf8 verification_planner.py --phase outputs --card "$cardDir/task.json" --api "$cardDir/verification_api.json" --plan-dir "$work/extract" --out "$work/outputs" --calls "$work/calls"
python -B -X utf8 verification_planner.py --phase mechanisms --card "$cardDir/task.json" --api "$cardDir/verification_api.json" --plan-dir "$work/extract" --out "$work/mechanisms" --calls "$work/calls"
```

iTransformer 使用 `examples/reproducebench/forecast` 和独立的工作目录。先审查源码是否访问外部资源或身份信息、是否遵守模式限制，再将新一轮单独冻结并比较。固定的离线命令只运行已复核的首轮版本。

## 来源审计

查看 [模型调用核对记录](calls.json)。本机保留了归档请求和返回，仓库只保存摘要和提取的程序。若有原始日志和 PDF，可用下方命令重新构造每一条请求，并检查响应中抽出的源码仅做了首尾空白规范化。没有日志时仍可使用离线重放。

```powershell
python -B -X utf8 -m evidence.auto_verification.trace --logs ../work/auto_verification_calls --out ../work/checked_calls.json
```
