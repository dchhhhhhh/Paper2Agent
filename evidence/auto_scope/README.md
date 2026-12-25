# 自主选题覆盖更广，仍可能看错观测位置

**明确复现哪个版本之后，Agent 还要选对要问的问题。** 在给出 SimVP 作者实现的条件下，三次独立选题都问到了分支合并、时间跳连和空间归一化。即使运行完全正确，也可能没有检查实际被改变的性质。见[最初三个程序和结果](INITIAL.md)。

## 三次提问如何分配

| 方案 | 第一轮 | 第二轮 | 第三轮 |
| --- | --- | --- | --- |
| 指定方向 | 参数归属、分辨率变化、边界延拓 | 同样三个问题 | 同样三个问题 |
| 独立选题 | [r1](generated/r1/discover.json) | [r2](generated/r2/discover.json) 仍围绕同三类问题 | [r3](generated/r3/discover.json) 主要改变了顺序 |
| 提供已问问题 | 共用 r1 | [d2](generated/d2/discover.json) 分支内部运算、空间跳连和读出 | [d3](generated/d3/discover.json) 分辨率变化顺序、瓶颈宽度和帧索引 |

每轮固定三个问题。自主选题时，提问者读论文、公开小配置和指定作者文件，程序生成者在独立会话收到同样材料和问题文本。所有被测实现和判分只在执行端加载。两条自主路线共用 r1，代码合计五份，加上[定向实验](../reference_scope/README.md)的三份作者版本程序，一共八份。这些对照由已知现象启发，按[自主选题](PROTOCOL.md)、[已问问题](DIVERSITY.md)和[其他样本](BREADTH.md)分次登记。

## 检查得更多，意味着放行更可靠吗

三份程序分别负责三组检查。只要一份失败就拒绝，三份都通过才放行。配对检出按任一程序在同名检查上放行母版、拒绝变体的并集计算。相同样本只计一次。第一组有三个指定方向的错例和一个额外梯度错例，其余组包含之前公开的所有回归和审核样本。

| 样本组 | 问题来源 | 正确放行 | 正确误拒 | 正确待核 | 配对检出 | 错误误放 | 错误待核 |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| [定向七例](run/summary.json) | 指定方向 | 2/3 | 0 | 1 | 3/4 | 1 | 0 |
| 同组 | 独立选题 | 2/3 | 0 | 1 | 0/4 | 3 | 1 |
| 同组 | 提供已问问题 | 1/3 | 1 | 1 | 0/4 | 3 | 1 |
| [其余十六例](breadth/summary.json) | 指定方向 | 4/5 | 0 | 1 | 2/11 | 3 | 6 |
| 同组 | 独立选题 | 4/5 | 0 | 1 | 3/11 | 2 | 6 |
| 同组 | 提供已问问题 | 4/5 | 0 | 1 | 5/11 | 4 | 2 |

在其他十六例中，提供已问问题后，多区分了[空间捷径置零](breadth/regression/d2.json)和[替换第一次上采样](breadth/audit/d3.json)。错误放行数也从 2 增至 4。不能只看检出增加。三条路线都没有完整覆盖梯度问题。

还要区分“检出”和“准确定位”。例如定向程序 [ref_r3](breadth/regression/ref_r3.json) 拒绝 v13 时给出网格重建误差，真实修改发生在前一层的激活函数。这个观测能区分两者，不能直接证明下采样写错了。独立程序 [r2](breadth/regression/r2.json) 对 v84 和 v91 提示通道间依赖异常，累计选题的 [d3](breadth/regression/d3.json) 直接测到帧索引转换出错。

## 追查一次错误拒绝

[d3 对 s05 的判断](run/d3.json)是输入端匹配，输出端 160/160 个特征平面不符。s05 先把四个分支拼接做独立组归一化，再拆成四块逐项相加。它与标准写法数学等价。程序按[来源标签](generated/d3/verifier.py#L296-L315)寻找第一个看起来已汇集四个分支的张量。

使用[只读运行跟踪](observe.py)复查，未修改生成程序。跟踪前后逐项结果一致。下表给出[完整记录](observer.json)中的节点编号。编号仅在该次执行内部有效。

| 观测 | 普通母版 | 合并归一化 s05 |
| --- | ---: | ---: |
| 验证程序选中的值 | 113 | 101 |
| 和解码端实际收到的值一致 | 113 | 107 |
| 两者最大绝对差 | 0 | 6.87067 |

节点 101、102、103、104 是从同一个合并张量切出的四块，都继承了全部来源标签。101 仅是第一块。105、106、107 才依次完成加法。选取 101 会把正确模型误判为帧顺序错误。**来源标签能帮助缩小查找范围，最终还需要比较消费者实际读取的数值。**

## 怎样复核

从仓库根目录运行。观测命令生成新文件，首次运行选择一个尚不存在的输出路径。原始生成日志与作者文件保留在本地，仓库包含[十次会话的记录摘要](calls.json)、[输出文件摘要](records.json)、模型生成代码和逐例判断。复核无需模型服务。

```powershell
python -B -X utf8 -m evidence.auto_scope.audit
python -B -X utf8 -m evidence.auto_scope.observe d3 baseline s05 --function unpacked_output --fields graph v par heads --out ../scope-observer-replay.json
python -B -X utf8 -m evidence.auto_scope.measure run --root ../questions-check --jobs 3
python -B -X utf8 -m evidence.auto_scope.measure summarize --root ../questions-check
python -B -X utf8 -m evidence.auto_scope.breadth run --root ../breadth-check --jobs 3
python -B -X utf8 -m evidence.auto_scope.breadth summarize --root ../breadth-check
```

定向七例的三份作者版本观测沿用上次对照结果。其他共有 5×7 和 8×16 次新增执行，均无外部执行异常。两个追加实验仍然限于已经公开的 SimVP 实现，不并入主实验的留出分数。
