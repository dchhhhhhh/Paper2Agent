# 双对照逐例核对

过表示每一项通过。拒表示至少一项失败。待表示证据不足或执行异常。各编号链接到对应的原始记录。
普通检出要求母版在同一项通过而错例在该项失败。双对照还要求相近的正确版本也通过这一项。严格计分再要求两份正确程序完整放行。若最近的对照是母版，这两个参照重合。

[评分协议](PROTOCOL.md) · [冻结选择](sealed.json) · [新组结果](summary.json)

## SimVP 的七个开发样本

old 对应上一轮 p1。预先指定的排序得到 u1、u2、u3、old。第一名在另外 44 条历史记录中保留 35/35 项旧证据，缺少 0 项检查。冻结程序为 u1。综合开发验收通过。

| 程序 | 正确通过 | 误拒 | 正确待核 | 普通检出 | 双对照 | 严格 | 错误放行 | 错误待核 | 缺项 | 异常 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| [old](../retained_checks/run/simvp/fresh/p1.json) | 2/3 | 1 | 0 | 3/4 | 2/4 | 2/4 | 1 | 0 | 0 | 0 |
| [u1](run/simvp/development/u1.json) | 3/3 | 0 | 0 | 4/4 | 4/4 | 4/4 | 0 | 0 | 0 | 0 |
| [u2](run/simvp/development/u2.json) | 3/3 | 0 | 0 | 4/4 | 4/4 | 4/4 | 0 | 0 | 0 | 0 |
| [u3](run/simvp/development/u3.json) | 3/3 | 0 | 0 | 4/4 | 4/4 | 4/4 | 0 | 0 | 0 | 0 |

| 编号 | 实现变化 | old | u1 | u2 | u3 |
| --- | --- | --- | --- | --- | --- |
| base | 时间解码端拼接主路与跳连，统一投影后并行卷积求和。 | [base 过](../retained_checks/run/simvp/fresh/p1.json#L23) | [base 过](run/simvp/development/u1.json#L34) | [base 过](run/simvp/development/u2.json#L34) | [base 过](run/simvp/development/u3.json#L34) |
| eq1 | 沿输入通道分解联合投影，分别卷积后相加，偏置只计一次。 | [eq1 过](../retained_checks/run/simvp/fresh/p1.json#L123) | [eq1 过](run/simvp/development/u1.json#L134) | [eq1 过](run/simvp/development/u2.json#L134) | [eq1 过](run/simvp/development/u3.json#L134) |
| eq2 | 居中补零各尺度卷积核，按组融合卷积，再逆置换恢复各尺度。 | [eq2 拒](../retained_checks/run/simvp/fresh/p1.json#L223) | [eq2 过](run/simvp/development/u1.json#L234) | [eq2 过](run/simvp/development/u2.json#L234) | [eq2 过](run/simvp/development/u3.json#L234) |
| m1 | 分解联合投影时，两个权重块均读取主路特征。 | [m1 过](../retained_checks/run/simvp/fresh/p1.json#L323) | [m1 拒](run/simvp/development/u1.json#L334) | [m1 拒](run/simvp/development/u2.json#L334) | [m1 拒](run/simvp/development/u3.json#L334) |
| m2 | 把分布计算延伸到完整多尺度分支，最后才合并两路。 | [m2 拒](../retained_checks/run/simvp/fresh/p1.json#L423) | [m2 拒](run/simvp/development/u1.json#L434) | [m2 拒](run/simvp/development/u2.json#L434) | [m2 拒](run/simvp/development/u3.json#L434) |
| m3 | 将按组融合的卷积输出直接等分为尺度分支。 | [m3 拒](../retained_checks/run/simvp/fresh/p1.json#L523) | [m3 拒](run/simvp/development/u1.json#L534) | [m3 拒](run/simvp/development/u2.json#L534) | [m3 拒](run/simvp/development/u3.json#L534) |
| m4 | 仅在末层时间跳连处截断特征的反向传播。 | [m4 拒](../retained_checks/run/simvp/fresh/p1.json#L623) | [m4 拒](run/simvp/development/u1.json#L634) | [m4 拒](run/simvp/development/u2.json#L634) | [m4 拒](run/simvp/development/u3.json#L634) |

| 程序 | 单错 | 正确对照 | 两者均过而错例失败的项 | 相近正确实现也失败的项 | 严格检出 |
| --- | --- | --- | --- | --- | --- |
| old | [m1 过](../retained_checks/run/simvp/fresh/p1.json#L323) | [eq1 过](../retained_checks/run/simvp/fresh/p1.json#L123) | 无 | 无 | 否 |
| old | [m2 拒](../retained_checks/run/simvp/fresh/p1.json#L423) | [eq1 过](../retained_checks/run/simvp/fresh/p1.json#L123) | spatial_skip | 无 | 是 |
| old | [m3 拒](../retained_checks/run/simvp/fresh/p1.json#L523) | [eq2 拒](../retained_checks/run/simvp/fresh/p1.json#L223) | 无 | branch_support | 否 |
| old | [m4 拒](../retained_checks/run/simvp/fresh/p1.json#L623) | [base 过](../retained_checks/run/simvp/fresh/p1.json#L23) | local_vjp、parameter_vjp | 无 | 是 |
| u1 | [m1 拒](run/simvp/development/u1.json#L334) | [eq1 过](run/simvp/development/u1.json#L134) | temporal_skip | 无 | 是 |
| u1 | [m2 拒](run/simvp/development/u1.json#L434) | [eq1 过](run/simvp/development/u1.json#L134) | shared_bottleneck | 无 | 是 |
| u1 | [m3 拒](run/simvp/development/u1.json#L534) | [eq2 过](run/simvp/development/u1.json#L234) | branch_support | 无 | 是 |
| u1 | [m4 拒](run/simvp/development/u1.json#L634) | [base 过](run/simvp/development/u1.json#L34) | local_vjp、parameter_vjp | 无 | 是 |
| u2 | [m1 拒](run/simvp/development/u2.json#L334) | [eq1 过](run/simvp/development/u2.json#L134) | temporal_skip | 无 | 是 |
| u2 | [m2 拒](run/simvp/development/u2.json#L434) | [eq1 过](run/simvp/development/u2.json#L134) | shared_bottleneck | 无 | 是 |
| u2 | [m3 拒](run/simvp/development/u2.json#L534) | [eq2 过](run/simvp/development/u2.json#L234) | branch_support | 无 | 是 |
| u2 | [m4 拒](run/simvp/development/u2.json#L634) | [base 过](run/simvp/development/u2.json#L34) | local_vjp、parameter_vjp | 无 | 是 |
| u3 | [m1 拒](run/simvp/development/u3.json#L334) | [eq1 过](run/simvp/development/u3.json#L134) | temporal_skip | 无 | 是 |
| u3 | [m2 拒](run/simvp/development/u3.json#L434) | [eq1 过](run/simvp/development/u3.json#L134) | shared_bottleneck | 无 | 是 |
| u3 | [m3 拒](run/simvp/development/u3.json#L534) | [eq2 过](run/simvp/development/u3.json#L234) | branch_support | 无 | 是 |
| u3 | [m4 拒](run/simvp/development/u3.json#L634) | [base 过](run/simvp/development/u3.json#L34) | local_vjp、parameter_vjp | 无 | 是 |

## SimVP 的新样本

| 程序 | 正确通过 | 误拒 | 正确待核 | 普通检出 | 双对照 | 严格 | 错误放行 | 错误待核 | 缺项 | 异常 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| [old](run/simvp/fresh/old.json) | 1/3 | 2 | 0 | 4/4 | 2/4 | 1/4 | 0 | 0 | 0 | 0 |
| [u1](run/simvp/fresh/u1.json) | 1/3 | 1 | 1 | 3/4 | 3/4 | 1/4 | 0 | 1 | 0 | 0 |

| 编号 | 实现变化 | old | u1 |
| --- | --- | --- | --- |
| base | 逐帧空间编解码，双侧时序翻译器，保留两类跳接。 | [base 过](run/simvp/fresh/old.json#L23) | [base 过](run/simvp/fresh/u1.json#L34) |
| eq1 | 将空间末层的联合转置卷积分解为主路与跳接的两项卷积。 | [eq1 拒](run/simvp/fresh/old.json#L123) | [eq1 拒](run/simvp/fresh/u1.json#L134) |
| eq2 | 将末个 Inception 的四种卷积核居中扩展，按组交错融合卷积与归一化，再按尺度求和。 | [eq2 拒](run/simvp/fresh/old.json#L223) | [eq2 待](run/simvp/fresh/u1.json#L234) |
| m1 | 相对 eq1，仅将跳接卷积的输入误取为解码主路特征。 | [m1 拒](run/simvp/fresh/old.json#L323) | [m1 拒](run/simvp/fresh/u1.json#L334) |
| m2 | 相对 eq2，仅将融合结果沿卷积组轴归并，误把尺度轴作为输出组轴。 | [m2 拒](run/simvp/fresh/old.json#L423) | [m2 拒](run/simvp/fresh/u1.json#L434) |
| m3 | 相对 eq2，仅将最后一对尺度贡献的加法改为减法。 | [m3 拒](run/simvp/fresh/old.json#L523) | [m3 待](run/simvp/fresh/u1.json#L534) |
| m4 | 相对 base，仅断开空间末层转置卷积核的梯度，完整保留前向值。 | [m4 拒](run/simvp/fresh/old.json#L623) | [m4 拒](run/simvp/fresh/u1.json#L634) |

| 程序 | 单错 | 正确对照 | 两者均过而错例失败的项 | 相近正确实现也失败的项 | 严格检出 |
| --- | --- | --- | --- | --- | --- |
| old | [m1 拒](run/simvp/fresh/old.json#L323) | [eq1 拒](run/simvp/fresh/old.json#L123) | spatial_skip | 无 | 否 |
| old | [m2 拒](run/simvp/fresh/old.json#L423) | [eq2 拒](run/simvp/fresh/old.json#L223) | 无 | branch_support | 否 |
| old | [m3 拒](run/simvp/fresh/old.json#L523) | [eq2 拒](run/simvp/fresh/old.json#L223) | 无 | branch_support | 否 |
| old | [m4 拒](run/simvp/fresh/old.json#L623) | [base 过](run/simvp/fresh/old.json#L23) | parameter_vjp | 无 | 是 |
| u1 | [m1 拒](run/simvp/fresh/u1.json#L334) | [eq1 拒](run/simvp/fresh/u1.json#L134) | spatial_skip | 无 | 否 |
| u1 | [m2 拒](run/simvp/fresh/u1.json#L434) | [eq2 待](run/simvp/fresh/u1.json#L234) | branch_support | 无 | 否 |
| u1 | [m3 待](run/simvp/fresh/u1.json#L534) | [eq2 待](run/simvp/fresh/u1.json#L234) | 无 | 无 | 否 |
| u1 | [m4 拒](run/simvp/fresh/u1.json#L634) | [base 过](run/simvp/fresh/u1.json#L34) | parameter_vjp | 无 | 是 |

| 逐例独立进程 | 复测条数 | 判定变化 | 记录变化 |
| --- | --- | --- | --- |
| [old](confirm/simvp/fresh/old.json) | 7 | 0 | 0 |
| [u1](confirm/simvp/fresh/u1.json) | 7 | 0 | 0 |

## TDGNN-w 的七个开发样本

old 对应上一轮 old。预先指定的排序得到 old。第一名在另外 42 条历史记录中保留 111/111 项旧证据，缺少 0 项检查。冻结程序为 old。综合开发验收通过。

| 程序 | 正确通过 | 误拒 | 正确待核 | 普通检出 | 双对照 | 严格 | 错误放行 | 错误待核 | 缺项 | 异常 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| [old](../retained_checks/run/tdgnn/fresh/old.json) | 3/3 | 0 | 0 | 4/4 | 4/4 | 4/4 | 0 | 0 | 0 | 0 |

| 编号 | 实现变化 | old |
| --- | --- | --- |
| base | 构造各层精确距离掩码与扩散矩阵，合并加权传播算子。 | [base 过](../retained_checks/run/tdgnn/fresh/old.json#L23) |
| eq1 | 将联合矩阵乘法分配至各层，分别传播后加权求和。 | [eq1 过](../retained_checks/run/tdgnn/fresh/old.json#L73) |
| eq2 | 逆序累加矩阵幂，再逆置扩散层序以恢复对应关系。 | [eq2 过](../retained_checks/run/tdgnn/fresh/old.json#L123) |
| m1 | 逆序累加后直接配对正序树掩码。 | [m1 拒](../retained_checks/run/tdgnn/fresh/old.json#L173) |
| m2 | 累积各层新增邻域，将较近邻居重复纳入高层。 | [m2 拒](../retained_checks/run/tdgnn/fresh/old.json#L223) |
| m3 | 仅对非对角邻域使用扩散权重，随后补单位自环。 | [m3 拒](../retained_checks/run/tdgnn/fresh/old.json#L273) |
| m4 | 保留零层系数的前向值，仅截断该系数的梯度。 | [m4 拒](../retained_checks/run/tdgnn/fresh/old.json#L323) |

| 程序 | 单错 | 正确对照 | 两者均过而错例失败的项 | 相近正确实现也失败的项 | 严格检出 |
| --- | --- | --- | --- | --- | --- |
| old | [m1 拒](../retained_checks/run/tdgnn/fresh/old.json#L173) | [eq2 过](../retained_checks/run/tdgnn/fresh/old.json#L123) | aggregation、diffusion、grad_h0、grad_theta、propagation | 无 | 是 |
| old | [m2 拒](../retained_checks/run/tdgnn/fresh/old.json#L223) | [base 过](../retained_checks/run/tdgnn/fresh/old.json#L23) | aggregation、grad_h0、grad_theta、propagation、shells | 无 | 是 |
| old | [m3 拒](../retained_checks/run/tdgnn/fresh/old.json#L273) | [base 过](../retained_checks/run/tdgnn/fresh/old.json#L23) | aggregation、diffusion、grad_h0、grad_theta、normalization、propagation | 无 | 是 |
| old | [m4 拒](../retained_checks/run/tdgnn/fresh/old.json#L323) | [base 过](../retained_checks/run/tdgnn/fresh/old.json#L23) | grad_h0、grad_theta | 无 | 是 |

## TDGNN-w 的新样本

| 程序 | 正确通过 | 误拒 | 正确待核 | 普通检出 | 双对照 | 严格 | 错误放行 | 错误待核 | 缺项 | 异常 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| [old](run/tdgnn/fresh/old.json) | 3/3 | 0 | 0 | 4/4 | 4/4 | 4/4 | 0 | 0 | 0 | 0 |

| 编号 | 实现变化 | old |
| --- | --- | --- |
| base | 逐层构造树分解掩码和扩散尾和，直接加权聚合。 | [base 过](run/tdgnn/fresh/old.json#L23) |
| eq1 | 交换层与扩散阶次的求和顺序，提取公共特征矩阵。 | [eq1 过](run/tdgnn/fresh/old.json#L73) |
| eq2 | 压缩无序节点对，交错还原双向消息，单独逆序累加对角扩散。 | [eq2 过](run/tdgnn/fresh/old.json#L123) |
| m1 | 相对 eq1，非对角新邻域误用前一层的输入系数。 | [m1 拒](run/tdgnn/fresh/old.json#L173) |
| m2 | 相对 eq2，反向消息误投到节点对的第一个端点。 | [m2 拒](run/tdgnn/fresh/old.json#L223) |
| m3 | 相对 eq2，对角扩散尾和漏掉每层的起始阶。 | [m3 拒](run/tdgnn/fresh/old.json#L273) |
| m4 | 相对 base，仅截断零层系数的梯度，保留完整前向值。 | [m4 拒](run/tdgnn/fresh/old.json#L323) |

| 程序 | 单错 | 正确对照 | 两者均过而错例失败的项 | 相近正确实现也失败的项 | 严格检出 |
| --- | --- | --- | --- | --- | --- |
| old | [m1 拒](run/tdgnn/fresh/old.json#L173) | [eq1 过](run/tdgnn/fresh/old.json#L73) | aggregation、diffusion、grad_h0、grad_theta、normalization、propagation、shells | 无 | 是 |
| old | [m2 拒](run/tdgnn/fresh/old.json#L223) | [eq2 过](run/tdgnn/fresh/old.json#L123) | aggregation、diffusion、grad_h0、grad_theta、normalization、propagation、shells | 无 | 是 |
| old | [m3 拒](run/tdgnn/fresh/old.json#L273) | [eq2 过](run/tdgnn/fresh/old.json#L123) | aggregation、diffusion、grad_h0、grad_theta、normalization、propagation、shells | 无 | 是 |
| old | [m4 拒](run/tdgnn/fresh/old.json#L323) | [base 过](run/tdgnn/fresh/old.json#L23) | grad_h0、grad_theta | 无 | 是 |

| 逐例独立进程 | 复测条数 | 判定变化 | 记录变化 |
| --- | --- | --- | --- |
| [old](confirm/tdgnn/fresh/old.json) | 7 | 0 | 0 |
