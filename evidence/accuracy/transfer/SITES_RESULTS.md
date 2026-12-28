# 从许多异常梯度追到同一行

原来的坐标复查，在 Traffic 的查询分支断开时发现 16 个受影响的参数张量。这次用同一套程序对原始生成的源码做干预。只在内存中恢复第 80 行的查询梯度，就能解释两个输入各 12,672 个梯度坐标的差异。输入归一化处的停止梯度没有被选入。两个 DKD 任务分别定位到第 98 行、第 108 行，保留了冻结教师的操作。

[预先固定的规则](SITES.md) · [测量前的提交](https://github.com/dchhhhhhh/Paper2Agent/commit/66d814d304c9ba1f10777bbec08bf2695579080b) · [实现](../../../paperflow/quality/stop_sites.py) · [逐输入记录](sites-results.json) · [分组汇总](sites-summary.json)

## 四条工作台任务

| 源码 | 两次输入各自受影响的张量数 | 每次受影响的坐标数 | 两次输入共同指向 | 修复后 |
| --- | ---: | ---: | --- | --- |
| traffic-reconnect · r0.py | 16 | 12,672 | 第 80 行，注意力查询 | 无梯度警报 |
| dkd-reconnect · r0.py | 1 | 6 | 第 98 行，目标类别分数 | 无梯度警报 |
| dkd-recovery · r0.py | 1 | 60 | 第 108 行，其他类别损失 | 无梯度警报 |
| traffic-repair · r0.py | 0 | 0 | 未发现梯度失配 | 无梯度警报 |

两种输入的梯度及数值证据指向 3 处历史修复，前后共检查 8 份实现。若只列所有实际经过的停止梯度操作，3 份中会有 3 份夹带无关位置。最后一个例子的错误是计算轴选错。它的反向传播和前向一致，须另外检查公式。

## 四种模型接口的新增输出条件

利用 iTransformer、DKD、SimVP、TDGNN-w 的模型输出，各做两个新投影，每个投影设六种条件。目标是在两次输入中都给出全部正确行号，且不夹带其他位置。下表的单处和组合方法使用同一批单处读数。出现多个最小解时不挑其中之一。

| 条件 | 限一次只处理一处 | 允许组合 | 其余表现 |
| --- | ---: | ---: | --- |
| 单处截断 | 8/8 | 8/8 | 逐位置复核通过 |
| 两处串联 | 0/8 | 8/8 | 只接一处时另一处仍阻断梯度 |
| 两处并联 | 0/8 | 8/8 | 只接一处仍有一个分支失配 |
| 组合有歧义 | 不计 | 不计 | 8/8 待核 |
| 钩子改变梯度 | 不计 | 不计 | 8/8 待核，未指向无关代码行 |
| 无故障 | 不计 | 不计 | 8/8 无新警报 |

两组处理的总干预数分别为 288 和 496，包含每个输入的各个候选组合，不包含构图与数值差分。能找全的条件从 8/24 到 24/24，其中 16 个只有允许输出多处才可能全对。两种方案都能找到 8 个原本只有一处的断点。断点都放在相同的输出包装代码里，变化的是底层模型、输出投影和输入。统计单位是 8 组场景，不能推断新论文内部实现一定同样有效。

## 真正位于其他网络内部的历史断点

原始 SimVP 和 TDGNN-w 实现中，两个图网络断点均定位。SimVP 第 125 行在两次输入中都能恢复全部受影响的梯度，仍然没有满足数值证据要求。对输入 774327，第 8 个张量（从 0 编号）的坐标 168，反向传播为 0，重放导数约 0.36187924，七个步幅只有最小的一个通过。协议要求至少连续两次，故保留待核。此组为 **2/3 找全，1/3 待核**。6 个正确对照和 13 个其他前向变体没有触发断点警报。这只说明没有检测到这类梯度问题。

## 实际使用与复核

只复查手头的一个任务时，执行第一条。`--sites` 单独运行。最后一条只需 Python 标准库，能检查归档中的枚举覆盖、逐次读数和判断。

```powershell
python -B -X utf8 -m paperflow --root ../work/p0/runs diagnose traffic-reconnect --sites
python -B -X utf8 -S -m evidence.accuracy.transfer.sites_score
```

已具备原始四条任务时，可以换新目录在 CPU 重放。源文件行号仅对相应指纹的实现有效。遇到论文有意停止梯度的设计，是否修改取决于论文证据。程序不会据此自动改代码或签发训练许可。

```powershell
$out = "../site-replay"
foreach ($t in "traffic-reconnect","dkd-reconnect","traffic-repair","dkd-recovery") {
    python -B -X utf8 -m paperflow --root ../work/p0/runs diagnose $t --sites --out "$out/jobs/$t.json"
    if ($LASTEXITCODE -ne 0) { throw $t }
}
python -B -X utf8 -m evidence.accuracy.transfer.sites_study --jobs "$out/jobs" --out $out
python -B -X utf8 -S -m evidence.accuracy.transfer.sites_score --root $out
```
