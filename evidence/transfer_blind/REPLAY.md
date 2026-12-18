# 如何独立复核迁移实验

在仓库根目录操作。所有输出参数都应使用尚未存在的目录或文件。冻结的实验各项哈希以 Git 中的原始文件字节为准。

## 只复核已有数据

安装项目 CPU 依赖后执行下列命令。无需模型、论文或数据集。

```powershell
python -B -X utf8 -m unittest discover -s tests -p test_transfer_blind.py -q
```

测试会从[逐项观测](run/observations.json)重算判定、[同名检查配对](run/pairs.json)和[分轮统计](run/summary.json)，并检查输入、验证程序、判分程序和原始记录的摘要。观察记录中的 `name` 对应 [SimVP 样本表](cases/simvp.md) 或 [TDGNN-w 样本表](cases/tdgnn.md)。同名检查只在相同任务、相同轮次和相同观测方式下匹配。

## 使用原来的 12 份验证程序重跑

```powershell
python -B -X utf8 -m evidence.transfer_blind.trial --out ../work/new_transfer_replay --jobs 3
```

每次 `verify(subject)` 只获得可调用的实现，传入的对象不带样本名称参数。执行器为每例创建一个临时目录，在独立 Python 进程中限制 PyTorch 为一个 CPU 线程，将 Python、NumPy 和 PyTorch 初始种子设为 2701。生成程序可能自行设置其他固定种子。每个子进程包含启动的超时为 90 秒。`--jobs` 允许 1 到 6 个并发进程。本命令直接运行每例，没有使用旧判定、外部参考实现或人工判据。本机原始采集按审核通过的程序分批保留未经汇总的结果，再统一判分。执行器隔离随机状态，不是用于运行任意不可信代码的安全沙箱。

以每个任务的首个正确实现为原版。按 `passed`、`failed`、`inconclusive` 三种原始判定分别计数。若关心实际部署时是否放行，请读 `majority`。若要研究能否区分受控错误，请读 `added`。其中只列出在原版通过而在错例失败的同名检查。三轮里两次有证据，与至少两次原始判为失败，是两个不同的问题。

## 审计生成来源

[输入清单](inputs.json)来自上轮提交 `9b47249` 和本次冻结的接口。可以直接检查旧生成流程是否改动。

```powershell
git diff 9b47249 -- verification_planner.py verification_trial.py model_call.py paper_analysis.py task_input.py examples/reproducebench/simvp/task.json examples/reproducebench/tdgnn/task.json
```

使用 [SimVP](https://arxiv.org/pdf/2206.05099) 与 [TDGNN](https://arxiv.org/pdf/2108.11022) 两份 PDF，分别放在 `examples/reproducebench/simvp/materials/paper.pdf` 与 `examples/reproducebench/tdgnn/materials/paper.pdf`。须采用与 `inputs.json` 中 SHA-256 一致的 PDF 与 pypdf 6.21.4。只在保留了原始本地模型调用日志的电脑上运行以下命令。

```powershell
python -B -X utf8 -m evidence.transfer_blind.trace --logs ../work/transfer_blind_calls --out ../work/checked_transfer_calls.json
```

它只比较已有文件，不联网。它重建请求正文、确认结构约束、清点尝试次数、验证页码和原文片段，并比对返回结果与归档程序。原始请求含论文全文，未纳入仓库。仓库内[调用摘要](calls.json)不包含私有会话标识。

## 发起一组新的生成实验

以下命令会实际调用已配置的 Codex CLI，按每篇三轮、每轮先提取再分别生成两种程序的方式运行。顺利完成时共 18 次调用。默认模型由本机 CLI 配置决定。保持公开输入和提示不变也不保证生成相同的源码。

```powershell
python -B -X utf8 -m evidence.transfer_blind.generate --out ../work/repeat_transfer_generated --logs ../work/repeat_transfer_calls --jobs 5
```

这会建立新的独立材料，不覆盖本次实验。新程序需要重新核对源码与观察权限，固定新摘要后再单独评测。仓库离线重跑命令只使用本轮已经审核的程序。
