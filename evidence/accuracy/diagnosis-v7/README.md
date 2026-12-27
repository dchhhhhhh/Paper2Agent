# 把两个输入各自的最大差异位置，带回另一份输入复查

在两条 DKD 和两条 Traffic 任务的 8 个版本上实际运行了 `--coordinates`。先完整重放[上一版诊断](../diagnosis-v6/README.md)，再按[事先约定的规则](../COORDINATES.md)核对每个候选。原先有 3 份初稿已确定梯度失配，但逐张量最大值无法给出两份输入共同确认的坐标。现在三份都得到共同示例，**三份都超过了完整定位的上限**。原判断不变，修复后的四个版本没有出现新候选。

| 初稿 | 两个输入都能复测的位置，按行优先展平、从 0 编号 | 如何理解 |
| --- | --- | --- |
| dkd-reconnect | `student_logits` 的 12、60 | 目标类损失的截断影响了学生分数的梯度 |
| dkd-recovery | `student_logits` 的 54、19 | 非目标类损失分支即使仍有梯度，斜率也会不对 |
| traffic-reconnect | `embedding.weight` 的 1526、1399 以及 `encoder.1.attention.qkv.weight` 的 340、720 | 上游的嵌入参数也受影响，不能据此建议修改嵌入层。检查计算图和[原有局部修复证据](../paths-v2/traffic/r1.diff)才知道断在查询分支 |
| traffic-repair | 未发现此类坐标 | [注意力轴错误](../../p0_live/itransformer/r1.diff)可以前后向自洽，仍要核对论文机制 |

每个示例都重新建立计算图，再把该位置的斜率与原函数的多个步长读数比较。同一学生分数槽位在不同输入下可能属于不同图像。以上数字指张量内的位置，没有直接给出某个类别、某个传感器或需要修补的代码行。

## 两种复核方式

首条命令对已有本机任务读取所有实现版本。第二条使用 Git 中的计数和读数，用标准库从头核对每次测量、两次输入取共同位置的规则、历史判断和训练许可。不需要图像或交通数据。如果本地重做四份同名报告，可给第二条命令加 `--compare ../reports-v7`，逐字段与归档比对。

```powershell
python -B -X utf8 -m paperflow --root ../work/p0/runs diagnose dkd-recovery --coordinates --out ../reports-v7/dkd-recovery.json
python -B -X utf8 -S -m evidence.accuracy.coordinate_cli
```

本轮诊断前后对照了原任务目录内 87 份源码、修复差异、权重和结构化记录，文件指纹全部相同。`scan_and_probe_calls` 只统计稀疏扫描和位置探针所用的原目标调用，不含创建投影、重建计算图和跨输入复查前后的一致性检查。候选超限时始终单列示例，保留更早的诊断，不作为训练许可。

[检查程序](../coordinate_cli.py) · [八份诊断摘要](summary.json) · [两份输入的读数](delta.json.gz) · [数值补查对照](../transfer/CURVATURE_RESULTS.md)
