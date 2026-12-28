# 对原始任务运行分项复查

在同一台 CPU 上重跑四条任务的全部八份实现。**这八份实现都没有触发额外的分项测量**。三份出现大范围梯度失配的实现超出四个坐标的完整定位范围，保留之前已经在两次输入中独立确认的例子。五份没有新的梯度线索。四份训练许可、每份原始读数和之前的判断都保持一致。

| 任务 | 修复前两个输入共同确认的坐标示例数 | 修复后 | 原流程如何决定修复 |
| --- | ---: | --- | --- |
| traffic-reconnect | 4 | 无新警报 | 注意力路径梯度失配 |
| dkd-reconnect | 2 | 无新警报 | 目标类别损失的梯度失配 |
| dkd-recovery | 2 | 无新警报 | 其他类别损失的梯度失配 |
| traffic-repair | 0 | 无新警报 | 注意力的计算轴与论文不符 |

同一个断路可以影响大量上游坐标。表内的坐标数不等于错误数。最后一条任务的梯度和前向相符，说明公式检查仍有必要。

[分项复查实验](../transfer/INCREMENT_RESULTS.md)在两个小网络上检验对弱损失分支的作用。这里检验的是相同的复查规则在早期真实任务上能否保持证据。`--increments` 包含 `--coordinates`，只对尚未确定、位置匹配且未超限的候选进一步复查。没有改变训练许可或修复模型的权限。测试中有可触发的弱信号、不可导点、原函数读数丢失和两次条件不一致等对照。

## 复查与使用

只用 Python 标准库执行 `python -B -X utf8 -S -m evidence.accuracy.increment_cli`，可根据已存的前一版证据重建报告并核对摘要。若有这四条原始任务及项目运行环境，可以在项目根目录运行下列命令。`$out` 必须是新的目录。

```powershell
$root = "../work/p0/runs"
$out = "../v8-replay"
foreach ($job in "traffic-reconnect","dkd-reconnect","traffic-repair","dkd-recovery") {
    python -B -X utf8 -m paperflow --root $root diagnose $job --increments --out "$out/$job.json"
    if ($LASTEXITCODE -ne 0) { throw $job }
}
python -B -X utf8 -S -m evidence.accuracy.increment_cli --compare $out
```

`--compare` 会检查新报告的所有字段。摘要只记录每次读数的规范化内容指纹、原模型和许可标识、附加测量次数及状态。完整报告留在本地。
