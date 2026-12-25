# 不预填函数名和变量名，能找回哪些证据

[通用观察工具](../../verification_observer.py)作用于已经审查过的 Python 验证函数。它给出排查线索，保留原函数的返回值，不能给被测模型打分。使用前需确认代码来源并在单独的受控进程中运行。跟踪会暂时持有中间张量引用，增加耗时和内存占用。

## 新增的两个入口

```python
from verification_observer import observe, compare_sites

control_checks, baseline = observe(verify, known_good)
trial_checks, variant = observe(verify, candidate)
changes = compare_sites(baseline, variant)
```

两个输入都是已经准备好的可调用对象。应当使用同一份验证程序并在每次执行前重新设置随机种子。若程序存在跨调用状态，应在两个新进程中分别取得记录，再比较。这里假设验证函数具有独立的模块全局字典。完整示例见[复跑入口](run.py)。

1. 只观察验证程序所在命名空间的 Python 调用。捕获函数返回的一对等形浮点张量，查找当前及同一程序外层函数中由字典组成的列表或元组。只读记录中同形、同类型的张量及简短的非负整数索引集合。无须提供特定论文、验证函数内部名称、编号或正确答案。
2. 原函数完成后，检查张量版本及有限性。对比两边的最大绝对差，保留每个值完全相同的记录编号。多重匹配全部保留，只有一侧匹配时另存最近距离。两侧都找不到时仅增加未匹配列计数。只在一次调用内比较编号。数值相同不能证明路径相同。
3. 两个执行之间按函数、行、记录字段和形状对齐。只对母版中两值相等、单列内各自唯一、该位置只出现一次的情形报告变化。候选重复出现时保留歧义。若缺少对应记录则计为观测不可用。记录任何正差值，不根据该差值宣告程序出错。舍入、正确的内部重排和真正的实现错误都可能引起变化。
4. 对验证程序内部抛出的若干种异常仅记录类型、函数、行号和次数。一处异常可以逐层传播，多个位置不等于多起故障。即使异常被程序捕获后最终给出待核，也有机会找到触发位置。正常分支也可能使用异常，仍须复查源代码。

## 覆盖边界

首版仅处理普通 CPU 稠密浮点张量，跳过未知子类、无版本记录的张量及激活的 PyTorch 分派模式。默认每次上限为 48 个有效张量对、1,536 条匹配列记录、单张量 262,144 个元素和累计 4,194,304 个保留元素。上限约束工具记录的规模，不限制原始程序分配的内存。工具无法恢复任意底层 C++ 操作或未保留在 Python 中的中间量。使用 `sys.settrace` 时若已有调试器会退出。测试环境为 Python 3.12 和 PyTorch 2.5.1 CPU。

## 保持比较独立

这是[跟踪反馈实验](../observation_repair/README.md)完成后的排查工具评估。它借鉴了已知的观测问题。当时 B 组实际使用的是[人工指定位置的测量](../auto_scope/observe.py)，没有接收此工具的新输出。程序先只接收可调用对象。父进程取得返回值后才读取存档判定，逐条比较检查名、结果和文字。最后单独对照此前定位的两条记录中的节点、来源标签、前驱和每个最大绝对差。重复实验不作为新的训练或新样本。

```powershell
python -B -X utf8 -m unittest discover -s tests -p test_verifier_observer.py -q
python -B -X utf8 -m evidence.auto_observation.run --out ../observer-repeat
python -B -X utf8 -m evidence.auto_observation.report --compare ../observer-repeat
```

三条命令依次做不带特定论文名的单元测试、带跟踪重放和对照存档。输出目录应为空或不存在。若只检查归档，直接运行 `python -B -X utf8 -m evidence.auto_observation.report`。
