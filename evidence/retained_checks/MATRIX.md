# 每份修订保住了哪些检查

过表示所有检查通过。检表示母版的某项检查通过、同一项在单错变体失败。待表示证据不足。误放与误拒按完整状态统计。链接给出每个样本的逐项证据。新组只用于评价。

## simvp · 历史回归

原程序为 fix2，本轮采用 p1。原程序在表中标为 old。

| 程序 | 正确放行 | 误拒 | 正确待核 | 配对检出 | 误放 | 缺项 | 配对项保留 | 新增项 | 达标 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| old | 16/17 | 0 | 1 | 27/27 | 0 | 0 | 35/35 | 0 | 否 |
| p1 | 17/17 | 0 | 0 | 27/27 | 0 | 0 | 35/35 | 0 | 是 |
| p2 | 17/17 | 0 | 0 | 27/27 | 0 | 0 | 35/35 | 0 | 是 |
| p3 | 17/17 | 0 | 0 | 27/27 | 0 | 0 | 35/35 | 0 | 是 |

没有缺项或配对项变化。

### 尚有待核、错判或发生变化的历史结论

| 样本 | 说明 | old | p1 | p2 | p3 |
| --- | --- | --- | --- | --- | --- |
| blind_a/eq1 | 将时间跳连的点卷积按输入通道分解为两项，仅加入一次偏置。 | [待](run/simvp/blind_a/old.json) | [过](run/simvp/blind_a/p1.json) | [过](run/simvp/blind_a/p2.json) | [过](run/simvp/blind_a/p3.json) |

## simvp · 另留实现

| 样本 | 预期 | 说明 | old | p1 | p2 | p3 |
| --- | --- | --- | --- | --- | --- | --- |
| base | 正确 | 时间解码端拼接主路与跳连，统一投影后并行卷积求和。 | [过](run/simvp/fresh/old.json) | [过](run/simvp/fresh/p1.json) | [过](run/simvp/fresh/p2.json) | [过](run/simvp/fresh/p3.json) |
| eq1 | 正确 | 沿输入通道分解联合投影，分别卷积后相加，偏置只计一次。 | [待](run/simvp/fresh/old.json) | [过](run/simvp/fresh/p1.json) | [过](run/simvp/fresh/p2.json) | [过](run/simvp/fresh/p3.json) |
| eq2 | 正确 | 居中补零各尺度卷积核，按组融合卷积，再逆置换恢复各尺度。 | [误拒](run/simvp/fresh/old.json) | [误拒](run/simvp/fresh/p1.json) | [误拒](run/simvp/fresh/p2.json) | [误拒](run/simvp/fresh/p3.json) |
| m1 | 错误 | 分解联合投影时，两个权重块均读取主路特征。 | [待](run/simvp/fresh/old.json) | [误放](run/simvp/fresh/p1.json) | [误放](run/simvp/fresh/p2.json) | [误放](run/simvp/fresh/p3.json) |
| m2 | 错误 | 把分布计算延伸到完整多尺度分支，最后才合并两路。 | [检](run/simvp/fresh/old.json) | [检](run/simvp/fresh/p1.json) | [检](run/simvp/fresh/p2.json) | [检](run/simvp/fresh/p3.json) |
| m3 | 错误 | 将按组融合的卷积输出直接等分为尺度分支。 | [检](run/simvp/fresh/old.json) | [检](run/simvp/fresh/p1.json) | [检](run/simvp/fresh/p2.json) | [检](run/simvp/fresh/p3.json) |
| m4 | 错误 | 仅在末层时间跳连处截断特征的反向传播。 | [检](run/simvp/fresh/old.json) | [检](run/simvp/fresh/p1.json) | [检](run/simvp/fresh/p2.json) | [检](run/simvp/fresh/p3.json) |

| 程序 | 单错变体 | 配对项 | 相对原版失去的配对项 |
| --- | --- | --- | --- |
| old | m1 | 无 | 无 |
| old | m2 | spatial_skip | 无 |
| old | m3 | branch_support | 无 |
| old | m4 | local_vjp、parameter_vjp | 无 |
| p1 | m1 | 无 | 无 |
| p1 | m2 | spatial_skip | 无 |
| p1 | m3 | branch_support | 无 |
| p1 | m4 | local_vjp、parameter_vjp | 无 |
| p2 | m1 | 无 | 无 |
| p2 | m2 | spatial_skip | 无 |
| p2 | m3 | branch_support | 无 |
| p2 | m4 | local_vjp、parameter_vjp | 无 |
| p3 | m1 | 无 | 无 |
| p3 | m2 | spatial_skip | 无 |
| p3 | m3 | branch_support | 无 |
| p3 | m4 | local_vjp、parameter_vjp | 无 |

### 候选与原版的新进程复核

| 程序 | 已执行 | 逐项状态改变的样本 | 原始记录变化的样本 |
| --- | --- | --- | --- |
| [old](confirm/simvp/fresh/old.json) | 7 | 无 | 无 |
| [p1](confirm/simvp/fresh/p1.json) | 7 | 无 | 无 |

## tdgnn · 历史回归

原程序为 r3，本轮采用 old。原程序在表中标为 old。

| 程序 | 正确放行 | 误拒 | 正确待核 | 配对检出 | 误放 | 缺项 | 配对项保留 | 新增项 | 达标 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| old | 16/16 | 0 | 0 | 26/26 | 0 | 0 | 111/111 | 0 | 是 |

没有缺项或配对项变化。

## tdgnn · 另留实现

| 样本 | 预期 | 说明 | old |
| --- | --- | --- | --- |
| base | 正确 | 构造各层精确距离掩码与扩散矩阵，合并加权传播算子。 | [过](run/tdgnn/fresh/old.json) |
| eq1 | 正确 | 将联合矩阵乘法分配至各层，分别传播后加权求和。 | [过](run/tdgnn/fresh/old.json) |
| eq2 | 正确 | 逆序累加矩阵幂，再逆置扩散层序以恢复对应关系。 | [过](run/tdgnn/fresh/old.json) |
| m1 | 错误 | 逆序累加后直接配对正序树掩码。 | [检](run/tdgnn/fresh/old.json) |
| m2 | 错误 | 累积各层新增邻域，将较近邻居重复纳入高层。 | [检](run/tdgnn/fresh/old.json) |
| m3 | 错误 | 仅对非对角邻域使用扩散权重，随后补单位自环。 | [检](run/tdgnn/fresh/old.json) |
| m4 | 错误 | 保留零层系数的前向值，仅截断该系数的梯度。 | [检](run/tdgnn/fresh/old.json) |

| 程序 | 单错变体 | 配对项 | 相对原版失去的配对项 |
| --- | --- | --- | --- |
| old | m1 | diffusion、propagation、aggregation、grad_h0、grad_theta | 无 |
| old | m2 | shells、propagation、aggregation、grad_h0、grad_theta | 无 |
| old | m3 | normalization、diffusion、propagation、aggregation、grad_h0、grad_theta | 无 |
| old | m4 | grad_h0、grad_theta | 无 |

### 候选与原版的新进程复核

| 程序 | 已执行 | 逐项状态改变的样本 | 原始记录变化的样本 |
| --- | --- | --- | --- |
| [old](confirm/tdgnn/fresh/old.json) | 7 | 无 | 无 |
