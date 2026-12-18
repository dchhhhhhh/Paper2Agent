# TDGNN-w 开发校准样本

依据 Wang 与 Derr 的 [Tree Decomposed Graph Neural Network，第 4–5 页，式 (4)–(9)](https://arxiv.org/pdf/2108.11022#page=4) 与公开的 `tdgnn/verification_api.json`。输入已包含 MLP 输出与有效层系数，返回 softmax 之前的表示。每次用 `subject(id)` 取出只接受 `(adj, h0, theta, K)` 的函数。标签与说明留在外层的 `CASES` 中。

记加自环后的对称归一化矩阵为 $S$，层算子为

$$
B_k = \bigl(\mathbf{1}_{S^k>0}-\mathbf{1}_{S^{k-1}>0}+I\bigr)
       \odot \sum_{t=k}^K S^t .
$$

这里的正值判断是逐元素的，$S^0=I$。层数由 $L=\operatorname{len}(\theta)-1$ 给出。即使某个节点没有恰好相距 $k$ 的邻居，该层仍保留对角线。

| 样本 | 预期 | 构造及理由 |
| --- | --- | --- |
| `baseline` | 正确 | 计算并保存从零到 $K$ 阶的幂。逐层形成 $B_k H^0$，用式 (9) 加权，零层项为 $\theta_0 H^0$。 |
| `combine_first` | 正确 | 合并为 $(\theta_0 I+\sum_{k=1}^L\theta_k B_k)H^0$。矩阵分配律保证前向及两个可训练输入的一阶导数在实数运算下相同。 |
| `row_walk` | 错误 | 只改变归一化。非正则图上相邻节点度数不等时，行归一化会改变边的权重。正则图上此差异会消失。 |
| `exact_power` | 错误 | 只将扩散和改为 $S^k$。当 $k<K$ 时，遗漏其余幂，包括自环产生的回返项。 |
| `frozen_skip` | 错误 | 只在 $\theta_0 H^0$ 中对 $H^0$ 停止梯度。前向和系数梯度保持原值，给定上游梯度 $G$ 时，输入表示的梯度缺少 $\theta_0G$。 |

这些是供开发时检查的固定被测函数，未包含打分逻辑。样本覆盖指定公式的部分实现差错，不能据此推断完整训练流程或其他实现的正确性。
