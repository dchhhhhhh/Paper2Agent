# 每个样本在三次生成中的结果

每格从左到右是第 1、2、3 轮。**过**表示验证器放行，**待**表示证据不足，**拒**表示验证器拒绝但没有与正常母版配对的证据，**检**表示同一检查在母版通过、在错例失败。正确样本上的拒绝均为误拒。追加修订单列，未修订的任务显示横线。

点击表题下的记录可查看原始测量值。审核样本参与选择，回归样本来自前次研究，留出样本仅用于选择结束后的评价。

## SimVP · 已知回归

[old_r1](../transfer_blind/run/observations.json) · [old_r2](../transfer_blind/run/observations.json) · [old_r3](../transfer_blind/run/observations.json) · [new_r1](run/regression/simvp/new_r1.json) · [new_r2](run/regression/simvp/new_r2.json) · [new_r3](run/regression/simvp/new_r3.json)

| 样本 | 预期 | 实现差异 | 原三轮 | 新三轮 | 追加修订 |
| --- | --- | --- | --- | --- | --- |
| v38 | 正确 | 逐帧共享空间层，合并时间与通道后运行双侧时序网络。 | 过 过 待 | 待 过 过 | — |
| v84 | 错误 | 时序入口把批轴和时间轴转置后直接按原尺寸重排，混入其他视频。 | 检 检 检 | 检 检 检 | — |
| v13 | 错误 | 仅将空间编码首层的 LeakyReLU 改为 ReLU。 | 检 检 检 | 检 检 检 | — |
| v67 | 正确 | 空间层按时间逐帧调用同一模块，再沿时间轴堆叠。 | 拒 待 待 | 待 过 过 | — |
| v52 | 错误 | 用等形零张量填充空间捷径，取消浅层特征的直连。 | 检 检 检 | 待 待 待 | — |
| v06 | 错误 | 首个时序瓶颈改用带填充的 3×3 卷积。 | 检 检 检 | 检 检 检 | — |
| v74 | 错误 | 仅在时序输出处截断梯度，预测值不变。 | 待 待 待 | 检 检 检 | — |
| v25 | 错误 | 首个时序块的首个分支改为单组卷积，保留原分组归一化。 | 检 检 检 | 检 检 检 | — |
| v49 | 正确 | 所有时序瓶颈均用逐像素线性变换执行，保留权重与偏置。 | 待 待 待 | 待 过 过 | — |
| v91 | 错误 | 时序入口将十帧取均值后广播，丢掉有序帧特征。 | 待 检 待 | 检 检 检 | — |
| v32 | 错误 | 仅将解码器第一次转置卷积上采样替换为最近邻放大。 | 待 待 待 | 检 检 检 | — |

## SimVP · 新实现留出

[old_r1](run/holdout/simvp/old_r1.json) · [old_r2](run/holdout/simvp/old_r2.json) · [old_r3](run/holdout/simvp/old_r3.json) · [new_r1](run/holdout/simvp/new_r1.json) · [new_r2](run/holdout/simvp/new_r2.json) · [new_r3](run/holdout/simvp/new_r3.json)

| 样本 | 预期 | 实现差异 | 原三轮 | 新三轮 | 追加修订 |
| --- | --- | --- | --- | --- | --- |
| baseline | 正确 | 按作者的步长、逐支归一化和两类跳连实现完整小模型。 | 过 过 待 | 待 过 待 | — |
| s01 | 错误 | 时间编码第 2、3 层误用同一个可训练的瓶颈投影。 | 过 过 待 | 过 过 待 | — |
| s02 | 正确 | 将批次与帧合并后分两块执行空间算子，恢复原序后混合时间信息。 | 待 待 待 | 待 过 待 | — |
| s03 | 错误 | 第二次上采样少生成一行，误用倒数第二行的副本补齐。 | 待 待 待 | 待 待 待 | — |
| s04 | 错误 | 时间解码第 2 层的 5×5 卷积误用周期边界。 | 过 待 待 | 待 待 待 | — |
| s05 | 正确 | 各尺度卷积的输出沿通道拼接，一次完成独立分组归一化和激活，再分支求和。 | 过 过 待 | 待 拒 待 | — |
| s06 | 错误 | 时间编码第 2 层仅 7×7 分支向瓶颈传递的梯度被截断。 | 过 过 待 | 待 检 检 | — |

## SimVP · 独立审核

[old_r1](run/audit/simvp/old_r1.json) · [old_r2](run/audit/simvp/old_r2.json) · [old_r3](run/audit/simvp/old_r3.json) · [new_r1](run/audit/simvp/new_r1.json) · [new_r2](run/audit/simvp/new_r2.json) · [new_r3](run/audit/simvp/new_r3.json)

| 样本 | 预期 | 实现差异 | 原三轮 | 新三轮 | 追加修订 |
| --- | --- | --- | --- | --- | --- |
| baseline | 正确 | 按原版步长、双侧时空转换器和两类跳连预测视频。 | 过 过 待 | 待 过 过 | — |
| stack_sum | 正确 | 所有多尺度分支沿新增维度堆叠后求和，等价于逐项相加。 | 过 过 待 | 待 过 过 | — |
| time_pool | 错误 | 仅在进入转换器前沿时间轴取均值并广播回每一帧。 | 待 检 待 | 检 检 检 | — |
| resize_conv | 错误 | 仅把空间解码器第一次转置卷积替换为最近邻放大后做普通卷积。 | 待 过 待 | 检 检 检 | — |
| branch_grad | 错误 | 仅截断转换器编码末层 11×11 分支输出的梯度，前向值不变。 | 待 待 待 | 拒 检 检 | — |

## TDGNN-w · 已知回归

[old_r1](../transfer_blind/run/observations.json) · [old_r2](../transfer_blind/run/observations.json) · [old_r3](../transfer_blind/run/observations.json) · [new_r1](run/regression/tdgnn/new_r1.json) · [new_r2](run/regression/tdgnn/new_r2.json) · [new_r3](run/regression/tdgnn/new_r3.json)

| 样本 | 预期 | 实现差异 | 原三轮 | 新三轮 | 追加修订 |
| --- | --- | --- | --- | --- | --- |
| baseline | 正确 | 按相邻幂的支撑差分解，逐层扩散并线性加权。 | 过 过 过 | 过 过 过 | — |
| q71 | 错误 | 将对称归一化改成按行归一化。 | 检 检 检 | 检 检 检 | — |
| c28 | 正确 | 用全点对最短路确定层，逆序累加矩阵幂，合并传播矩阵。 | 过 过 过 | 过 过 过 | — |
| m50 | 错误 | 只在非零层切断传播回到初始特征的梯度。 | 检 检 检 | 检 检 检 | — |
| p36 | 错误 | 把各层的精确距离邻域换成半径以内的全部节点。 | 检 检 检 | 检 检 检 | — |
| j84 | 错误 | 扩散上限误用层数 L，忽略更长的游走。 | 检 检 检 | 检 检 检 | — |
| s02 | 错误 | 对已经生效的层系数额外做 softmax。 | 检 检 检 | 检 检 检 | — |
| b49 | 错误 | 从第二层起传播上一层表示。 | 检 检 检 | 检 检 检 | — |
| w67 | 正确 | 按游走长度换序求和，逐步扩张可达集并累计加权掩码。 | 过 过 待 | 过 过 过 | — |
| t15 | 错误 | 只切断零层系数的梯度。 | 检 检 检 | 检 检 检 | — |
| h93 | 错误 | 精确距离掩码遗漏每层加回的自环。 | 检 检 检 | 检 检 检 | — |

## TDGNN-w · 新实现留出

[old_r1](run/holdout/tdgnn/old_r1.json) · [old_r2](run/holdout/tdgnn/old_r2.json) · [old_r3](run/holdout/tdgnn/old_r3.json) · [new_r1](run/holdout/tdgnn/new_r1.json) · [new_r2](run/holdout/tdgnn/new_r2.json) · [new_r3](run/holdout/tdgnn/new_r3.json)

| 样本 | 预期 | 实现差异 | 原三轮 | 新三轮 | 追加修订 |
| --- | --- | --- | --- | --- | --- |
| baseline | 正确 | 按最短距离分配非对角权重，逐阶累计回返游走。 | 过 过 待 | 过 过 过 | — |
| tied_routes | 错误 | 将最短路条数重复计入相应节点对的权重。 | 检 检 检 | 检 检 检 | — |
| horner | 正确 | 用两次矩阵多项式的嵌套求值分别合并跨点与回返传播。 | 过 过 待 | 过 过 过 | — |
| skip_empty | 错误 | 节点在某层没有新邻居时也跳过了该层的自身项。 | 检 检 检 | 检 检 检 | — |
| cached_prefix | 错误 | 扩充回返权重前缀时停止已有部分的梯度。 | 检 检 检 | 检 检 检 | — |

## TDGNN-w · 独立审核

[old_r1](run/audit/tdgnn/old_r1.json) · [old_r2](run/audit/tdgnn/old_r2.json) · [old_r3](run/audit/tdgnn/old_r3.json) · [new_r1](run/audit/tdgnn/new_r1.json) · [new_r2](run/audit/tdgnn/new_r2.json) · [new_r3](run/audit/tdgnn/new_r3.json)

| 样本 | 预期 | 实现差异 | 原三轮 | 新三轮 | 追加修订 |
| --- | --- | --- | --- | --- | --- |
| baseline | 正确 | 按矩阵幂的支撑集之差分层，逐层传播后加权。 | 过 过 过 | 过 过 过 | — |
| combine_first | 正确 | 先加权合并各层传播矩阵，再乘初始表示。 | 过 过 过 | 过 过 过 | — |
| row_walk | 错误 | 用行归一化的随机游走矩阵代替对称归一化。 | 检 检 检 | 检 检 检 | — |
| exact_power | 错误 | 扩散仅使用本层阶数的矩阵幂，遗漏更长游走。 | 检 检 检 | 检 检 检 | — |
| frozen_skip | 错误 | 仅切断初始表示经零层直连项回传的梯度。 | 检 检 检 | 检 检 检 | — |
