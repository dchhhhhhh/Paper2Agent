# 从观测位置到独立反例

本轮在[上次结果](../verification_upgrade/README.md)的基础上，研究生成式验证程序能否选对测量位置，并在多条路径同时存在时发现缺失的计算。已公开的留出样本进入开发回归集。两组新留出在程序冻结后分别评价。

## 先核实反例能否成立

两篇各保留 1 个母版、2 个正确变体和 4 个单错变体。挑战生成器可看上轮入选程序。独立复核者只看论文、接口和样本。每组还需对比实际前向与梯度。三个种子下，等价实现的归一化差异都要小于等于 2×10⁻⁵，错误实现至少两次达到 5×10⁻⁵。不同实现的数字差异只能说明行为发生了变化，标签仍需数学依据。

- [SimVP 初稿复核](products/simvp/challenge/0/judge.json)指出，不能凭论文把分支取最大值定为错误。初稿保留供追溯。生成器将该例改为最后一层仅使用一种尺度，重新通过了[独立审核](products/simvp/challenge/1/judge.json)和[数值自检](products/simvp/challenge/1/quality.json)。
- [TDGNN-w 挑战组](products/tdgnn/challenge/0/subjects.py)包含奇环、多路径权重、有限步传播和特征子空间梯度四种失误。[三组数值](products/tdgnn/challenge/0/quality.json)中，最后一种可以保持前向结果，改变输入梯度。

## 怎么读这套代码

| 文件 | 负责的工作 |
| --- | --- |
| [共享提示及代码修改](../../verification_cycle.py) | 逐输出追踪、实际下游输入、多条件干预、自动挑战和独立复核。模型只返回针对原始行号的改动。 |
| [独立生成](produce.py) | 按 SHA-256 核对上一轮原文、公开接口和每轮机制规格，分别调用独立的模型会话。 |
| [样本质量审核](panels.py) | 检查代码权限与摘要。另一次模型复核和三次固定种子的数值自检共同决定标签能否纳入。 |
| [观测](run.py) | 一个样本一个进程。只传入被测对象，记录通过、失败或待核及实际测量值。 |
| [比较与选择](assess.py) | 使用开发数据选出候选，按需修订。两题都选定后才能打开新留出。 |

实验方案见 [PROTOCOL.md](PROTOCOL.md)。输入与判分逻辑的指纹分别保存在 [inputs.json](inputs.json) 和 [policy.json](policy.json)。SHA-256 用于确认文件是否一致。执行前仍需审核生成代码，子进程隔离不构成安全沙箱。

执行期间有一次源代码审核工具修正。最早版本拦截了对验证器内部两个空记录对象的属性复制。核实调用位置后，仅允许局部创建的空记录对象间使用 `vars(a).update(vars(b))`，继续禁止读取被测对象的属性表。修正未改动任何生成代码、样本资格、计分或排序规则。原始清单见 [e4be184](https://github.com/dchhhhhhh/Paper2Agent/blob/e4be18423c4014838ac2899ca4a292491f087708/evidence/verifier_cycle/policy.json)。

在仓库根目录运行下列命令，可离线检查样本与判分要求，无需模型服务。

```powershell
python -B -X utf8 -m unittest discover -s tests -p test_verifier_cycle.py -q
```
