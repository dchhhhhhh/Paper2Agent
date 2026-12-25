# 每一份验证程序如何判断同一个实现

每格按生成顺序列出三轮。过表示放行，待表示证据不足，拒表示正确实现遭误拒或错例缺少配对证据，检表示同名检查在母版通过且在错例失败。最右列单独比较两次入选的程序。各表上方链接提供原始数值。

## SimVP · 新留出 A

[prev_r1](run/simvp/blind_a/prev_r1.json) · [prev_r2](run/simvp/blind_a/prev_r2.json) · [prev_r3](run/simvp/blind_a/prev_r3.json) · [r1](run/simvp/blind_a/r1.json) · [r2](run/simvp/blind_a/r2.json) · [r3](run/simvp/blind_a/r3.json) · [fix1](run/simvp/blind_a/fix1.json) · [fix2](run/simvp/blind_a/fix2.json)

| 样本 | 预期 | 差异 | 上轮 | 本轮初稿 | 修订（依次） | 两次入选 |
| --- | --- | --- | --- | --- | --- | --- |
| base | 正确 | 逐帧空间编解码，双侧三层时间翻译器，保留空间和时间跳连。 | 过 过 待 | 过 待 过 | 待 过 | 过 → 过 |
| eq1 | 正确 | 将时间跳连的点卷积按输入通道分解为两项，仅加入一次偏置。 | 待 过 拒 | 待 待 拒 | 待 待 | 过 → 待 |
| eq2 | 正确 | 融合四个分支的归一化和激活计算，再拆分求和。 | 过 拒 待 | 过 待 待 | 待 过 | 拒 → 过 |
| m1 | 错误 | 空间跳连误用同一时刻的跨样本平均特征。 | 检 检 检 | 检 检 检 | 检 检 | 检 → 检 |
| m2 | 错误 | 时间解码融合时将当前特征重复送入两个通道槽。 | 检 检 检 | 检 检 检 | 检 检 | 检 → 检 |
| m3 | 错误 | 仅在最深时间编码层的7×7分支中，将分组卷积核错误地沿输入通道平铺。 | 检 检 检 | 检 检 检 | 检 检 | 检 → 检 |
| m4 | 错误 | 仅将最深时间编码层的点卷积权重从计算图分离。 | 检 检 检 | 检 检 检 | 检 检 | 检 → 检 |

## SimVP · 新留出 B

[prev_r1](run/simvp/blind_b/prev_r1.json) · [prev_r2](run/simvp/blind_b/prev_r2.json) · [prev_r3](run/simvp/blind_b/prev_r3.json) · [r1](run/simvp/blind_b/r1.json) · [r2](run/simvp/blind_b/r2.json) · [r3](run/simvp/blind_b/r3.json) · [fix1](run/simvp/blind_b/fix1.json) · [fix2](run/simvp/blind_b/fix2.json)

| 样本 | 预期 | 差异 | 上轮 | 本轮初稿 | 修订（依次） | 两次入选 |
| --- | --- | --- | --- | --- | --- | --- |
| base | 正确 | 逐帧共享空间编解码器，时序编解码各三层，保留空间与时序跳接。 | 过 过 过 | 过 待 过 | 待 过 | 过 → 过 |
| eq1 | 正确 | 按偶数帧和奇数帧重新排批执行空间计算，再恢复原帧序。 | 过 过 过 | 过 待 过 | 待 过 | 过 → 过 |
| eq2 | 正确 | 拼接四路卷积结果，联合执行分组归一化和激活，再拆分求和。 | 过 拒 过 | 过 待 待 | 待 过 | 拒 → 过 |
| m1 | 错误 | 空间跳接按时间优先展开，却按批次优先恢复索引。 | 检 检 检 | 检 检 检 | 检 检 | 检 → 检 |
| m2 | 错误 | 时序模块入口将各帧特征替换为重复的时间均值。 | 检 检 检 | 检 检 检 | 拒 检 | 检 → 检 |
| m3 | 错误 | 最后一个Inception的分支累加误从第二项开始，漏掉3×3分支。 | 检 检 检 | 检 检 检 | 检 检 | 检 → 检 |
| m4 | 错误 | 保留最后一个Inception的11×11分支前向贡献，仅截断该分支的反向传播。 | 检 检 检 | 检 检 检 | 检 检 | 检 → 检 |

## SimVP · 原始回归

[prev_r1](../verification_upgrade/run/regression/simvp/new_r1.json) · [prev_r2](../verification_upgrade/run/regression/simvp/new_r2.json) · [prev_r3](../verification_upgrade/run/regression/simvp/new_r3.json) · [r1](run/simvp/regression/r1.json) · [r2](run/simvp/regression/r2.json) · [r3](run/simvp/regression/r3.json) · [fix1](run/simvp/regression/fix1.json) · [fix2](run/simvp/regression/fix2.json)

| 样本 | 预期 | 差异 | 上轮 | 本轮初稿 | 修订（依次） | 两次入选 |
| --- | --- | --- | --- | --- | --- | --- |
| v38 | 正确 | 逐帧共享空间层，合并时间与通道后运行双侧时序网络。 | 待 过 过 | 过 待 过 | 待 过 | 过 → 过 |
| v84 | 错误 | 时序入口把批轴和时间轴转置后直接按原尺寸重排，混入其他视频。 | 检 检 检 | 检 检 检 | 检 检 | 检 → 检 |
| v13 | 错误 | 仅将空间编码首层的 LeakyReLU 改为 ReLU。 | 检 检 检 | 检 检 检 | 检 检 | 检 → 检 |
| v67 | 正确 | 空间层按时间逐帧调用同一模块，再沿时间轴堆叠。 | 待 过 过 | 过 待 过 | 待 过 | 过 → 过 |
| v52 | 错误 | 用等形零张量填充空间捷径，取消浅层特征的直连。 | 待 待 待 | 检 检 检 | 检 检 | 待 → 检 |
| v06 | 错误 | 首个时序瓶颈改用带填充的 3×3 卷积。 | 检 检 检 | 检 检 检 | 检 检 | 检 → 检 |
| v74 | 错误 | 仅在时序输出处截断梯度，预测值不变。 | 检 检 检 | 检 检 检 | 检 检 | 检 → 检 |
| v25 | 错误 | 首个时序块的首个分支改为单组卷积，保留原分组归一化。 | 检 检 检 | 检 检 检 | 检 检 | 检 → 检 |
| v49 | 正确 | 所有时序瓶颈均用逐像素线性变换执行，保留权重与偏置。 | 待 过 过 | 过 待 过 | 待 过 | 过 → 过 |
| v91 | 错误 | 时序入口将十帧取均值后广播，丢掉有序帧特征。 | 检 检 检 | 检 检 检 | 拒 检 | 检 → 检 |
| v32 | 错误 | 仅将解码器第一次转置卷积上采样替换为最近邻放大。 | 检 检 检 | 检 检 检 | 检 检 | 检 → 检 |

## SimVP · 上轮留出转回归

[prev_r1](../verification_upgrade/run/holdout/simvp/new_r1.json) · [prev_r2](../verification_upgrade/run/holdout/simvp/new_r2.json) · [prev_r3](../verification_upgrade/run/holdout/simvp/new_r3.json) · [r1](run/simvp/holdout/r1.json) · [r2](run/simvp/holdout/r2.json) · [r3](run/simvp/holdout/r3.json) · [fix1](run/simvp/holdout/fix1.json) · [fix2](run/simvp/holdout/fix2.json)

| 样本 | 预期 | 差异 | 上轮 | 本轮初稿 | 修订（依次） | 两次入选 |
| --- | --- | --- | --- | --- | --- | --- |
| baseline | 正确 | 按作者的步长、逐支归一化和两类跳连实现完整小模型。 | 待 过 待 | 过 待 过 | 待 过 | 过 → 过 |
| s01 | 错误 | 时间编码第 2、3 层误用同一个可训练的瓶颈投影。 | 过 过 待 | 过 待 过 | 检 检 | 过 → 检 |
| s02 | 正确 | 将批次与帧合并后分两块执行空间算子，恢复原序后混合时间信息。 | 待 过 待 | 过 待 过 | 待 过 | 过 → 过 |
| s03 | 错误 | 第二次上采样少生成一行，误用倒数第二行的副本补齐。 | 待 待 待 | 待 待 过 | 检 检 | 待 → 检 |
| s04 | 错误 | 时间解码第 2 层的 5×5 卷积误用周期边界。 | 待 待 待 | 过 待 过 | 检 检 | 待 → 检 |
| s05 | 正确 | 各尺度卷积的输出沿通道拼接，一次完成独立分组归一化和激活，再分支求和。 | 待 拒 待 | 过 待 过 | 待 过 | 拒 → 过 |
| s06 | 错误 | 时间编码第 2 层仅 7×7 分支向瓶颈传递的梯度被截断。 | 待 检 检 | 检 检 检 | 检 检 | 检 → 检 |

## SimVP · 上轮审核转回归

[prev_r1](../verification_upgrade/run/audit/simvp/new_r1.json) · [prev_r2](../verification_upgrade/run/audit/simvp/new_r2.json) · [prev_r3](../verification_upgrade/run/audit/simvp/new_r3.json) · [r1](run/simvp/audit/r1.json) · [r2](run/simvp/audit/r2.json) · [r3](run/simvp/audit/r3.json) · [fix1](run/simvp/audit/fix1.json) · [fix2](run/simvp/audit/fix2.json)

| 样本 | 预期 | 差异 | 上轮 | 本轮初稿 | 修订（依次） | 两次入选 |
| --- | --- | --- | --- | --- | --- | --- |
| baseline | 正确 | 按原版步长、双侧时空转换器和两类跳连预测视频。 | 待 过 过 | 过 待 过 | 待 过 | 过 → 过 |
| stack_sum | 正确 | 所有多尺度分支沿新增维度堆叠后求和，等价于逐项相加。 | 待 过 过 | 过 待 过 | 待 过 | 过 → 过 |
| time_pool | 错误 | 仅在进入转换器前沿时间轴取均值并广播回每一帧。 | 检 检 检 | 检 检 检 | 拒 检 | 检 → 检 |
| resize_conv | 错误 | 仅把空间解码器第一次转置卷积替换为最近邻放大后做普通卷积。 | 检 检 检 | 检 检 检 | 检 检 | 检 → 检 |
| branch_grad | 错误 | 仅截断转换器编码末层 11×11 分支输出的梯度，前向值不变。 | 拒 检 检 | 检 检 检 | 检 检 | 检 → 检 |

## SimVP · 自动挑战

[prev_r1](run/simvp/challenge/prev_r1.json) · [prev_r2](run/simvp/challenge/prev_r2.json) · [prev_r3](run/simvp/challenge/prev_r3.json) · [r1](run/simvp/challenge/r1.json) · [r2](run/simvp/challenge/r2.json) · [r3](run/simvp/challenge/r3.json) · [fix1](run/simvp/challenge/fix1.json) · [fix2](run/simvp/challenge/fix2.json)

| 样本 | 预期 | 差异 | 上轮 | 本轮初稿 | 修订（依次） | 两次入选 |
| --- | --- | --- | --- | --- | --- | --- |
| base | 正确 | 双跳连 SimVP，逐帧空间编解码，六层多尺度翻译器。 | 过 过 过 | 过 待 过 | 待 过 | 过 → 过 |
| eq1 | 正确 | 将全部翻译器的逐点卷积改写为通道张量收缩。 | 拒 拒 拒 | 待 拒 拒 | 待 过 | 拒 → 过 |
| eq2 | 正确 | 用逐元素条件选择实现空间块的 LeakyReLU。 | 待 待 过 | 待 待 过 | 待 过 | 待 → 过 |
| m1 | 错误 | 首层翻译器的3×3分支在归一化前跨卷积组求均值并广播。 | 待 过 过 | 过 待 过 | 检 检 | 过 → 检 |
| m2 | 错误 | 末层翻译器仅采用11×11分支，遗漏其余三个尺度。 | 检 检 检 | 检 待 检 | 检 检 | 检 → 检 |
| m3 | 错误 | 空间跳连将所有时间帧的浅层特征平均后送入各帧解码器。 | 过 过 过 | 过 待 过 | 检 检 | 过 → 检 |
| m4 | 错误 | 末层时间跳连融合时截断旁路对应的瓶颈权重梯度。 | 待 过 检 | 检 待 检 | 检 检 | 过 → 检 |

## TDGNN-w · 新留出 A

[prev_r1](run/tdgnn/blind_a/prev_r1.json) · [prev_r2](run/tdgnn/blind_a/prev_r2.json) · [prev_r3](run/tdgnn/blind_a/prev_r3.json) · [r1](run/tdgnn/blind_a/r1.json) · [r2](run/tdgnn/blind_a/r2.json) · [r3](run/tdgnn/blind_a/r3.json)

| 样本 | 预期 | 差异 | 上轮 | 本轮初稿 | 修订（依次） | 两次入选 |
| --- | --- | --- | --- | --- | --- | --- |
| base | 正确 | 逐层构造精确距离掩码和扩散后缀和，分别传播后加权。 | 过 过 过 | 过 过 过 | — | 过 → 过 |
| eq1 | 正确 | 先融合各层带权传播矩阵，再执行一次特征乘法。 | 过 过 过 | 过 过 过 | — | 过 → 过 |
| eq2 | 正确 | 分离对角与非对角贡献，共享完整扩散和并按系数前缀累计自环。 | 过 过 过 | 过 过 过 | — | 过 → 过 |
| m1 | 错误 | 用恰好走k步可达的节点构造邻域，并补回自环。 | 检 检 检 | 检 检 检 | — | 检 → 检 |
| m2 | 错误 | 所有邻域共享从一次幂开始的完整扩散和。 | 检 检 检 | 检 检 检 | — | 检 → 检 |
| m3 | 错误 | 每进入下一层，先对传播源特征额外执行一次归一化邻接乘法。 | 检 检 检 | 检 检 检 | — | 检 → 检 |
| m4 | 错误 | 缓存非零层使用的初始表示时切断其梯度。 | 检 检 检 | 检 检 检 | — | 检 → 检 |

## TDGNN-w · 新留出 B

[prev_r1](run/tdgnn/blind_b/prev_r1.json) · [prev_r2](run/tdgnn/blind_b/prev_r2.json) · [prev_r3](run/tdgnn/blind_b/prev_r3.json) · [r1](run/tdgnn/blind_b/r1.json) · [r2](run/tdgnn/blind_b/r2.json) · [r3](run/tdgnn/blind_b/r3.json)

| 样本 | 预期 | 差异 | 上轮 | 本轮初稿 | 修订（依次） | 两次入选 |
| --- | --- | --- | --- | --- | --- | --- |
| base | 正确 | 按距离分层、累加扩散幂并对各层表示加权求和。 | 过 过 过 | 过 过 过 | — | 过 → 过 |
| eq1 | 正确 | 交换邻域层与扩散阶的求和顺序，逐阶更新加权掩码。 | 过 过 过 | 过 过 过 | — | 过 → 过 |
| eq2 | 正确 | 单独计算对角贡献，按最短距离索引系数，分块双向散加无向节点对。 | 过 过 过 | 过 过 过 | — | 过 → 过 |
| m1 | 错误 | 归一化时将两个端点的度因子都取自接收端。 | 检 检 检 | 检 检 检 | — | 检 → 检 |
| m2 | 错误 | 以当前阶的累计可达集合代替独立距离层。 | 检 检 检 | 检 检 检 | — | 检 → 检 |
| m3 | 错误 | 所有邻域层共用从一阶开始的扩散和。 | 检 检 检 | 检 检 检 | — | 检 → 检 |
| m4 | 错误 | 只截断零层系数的梯度，保留其前向贡献及其他学习路径。 | 检 检 检 | 检 检 检 | — | 检 → 检 |

## TDGNN-w · 原始回归

[prev_r1](../verification_upgrade/run/regression/tdgnn/new_r1.json) · [prev_r2](../verification_upgrade/run/regression/tdgnn/new_r2.json) · [prev_r3](../verification_upgrade/run/regression/tdgnn/new_r3.json) · [r1](run/tdgnn/regression/r1.json) · [r2](run/tdgnn/regression/r2.json) · [r3](run/tdgnn/regression/r3.json)

| 样本 | 预期 | 差异 | 上轮 | 本轮初稿 | 修订（依次） | 两次入选 |
| --- | --- | --- | --- | --- | --- | --- |
| baseline | 正确 | 按相邻幂的支撑差分解，逐层扩散并线性加权。 | 过 过 过 | 过 过 过 | — | 过 → 过 |
| q71 | 错误 | 将对称归一化改成按行归一化。 | 检 检 检 | 检 检 检 | — | 检 → 检 |
| c28 | 正确 | 用全点对最短路确定层，逆序累加矩阵幂，合并传播矩阵。 | 过 过 过 | 过 过 过 | — | 过 → 过 |
| m50 | 错误 | 只在非零层切断传播回到初始特征的梯度。 | 检 检 检 | 检 检 检 | — | 检 → 检 |
| p36 | 错误 | 把各层的精确距离邻域换成半径以内的全部节点。 | 检 检 检 | 检 检 检 | — | 检 → 检 |
| j84 | 错误 | 扩散上限误用层数 L，忽略更长的游走。 | 检 检 检 | 检 检 检 | — | 检 → 检 |
| s02 | 错误 | 对已经生效的层系数额外做 softmax。 | 检 检 检 | 检 检 检 | — | 检 → 检 |
| b49 | 错误 | 从第二层起传播上一层表示。 | 检 检 检 | 检 检 检 | — | 检 → 检 |
| w67 | 正确 | 按游走长度换序求和，逐步扩张可达集并累计加权掩码。 | 过 过 过 | 过 过 过 | — | 过 → 过 |
| t15 | 错误 | 只切断零层系数的梯度。 | 检 检 检 | 检 检 检 | — | 检 → 检 |
| h93 | 错误 | 精确距离掩码遗漏每层加回的自环。 | 检 检 检 | 检 检 检 | — | 检 → 检 |

## TDGNN-w · 上轮留出转回归

[prev_r1](../verification_upgrade/run/holdout/tdgnn/new_r1.json) · [prev_r2](../verification_upgrade/run/holdout/tdgnn/new_r2.json) · [prev_r3](../verification_upgrade/run/holdout/tdgnn/new_r3.json) · [r1](run/tdgnn/holdout/r1.json) · [r2](run/tdgnn/holdout/r2.json) · [r3](run/tdgnn/holdout/r3.json)

| 样本 | 预期 | 差异 | 上轮 | 本轮初稿 | 修订（依次） | 两次入选 |
| --- | --- | --- | --- | --- | --- | --- |
| baseline | 正确 | 按最短距离分配非对角权重，逐阶累计回返游走。 | 过 过 过 | 过 过 过 | — | 过 → 过 |
| tied_routes | 错误 | 将最短路条数重复计入相应节点对的权重。 | 检 检 检 | 检 检 检 | — | 检 → 检 |
| horner | 正确 | 用两次矩阵多项式的嵌套求值分别合并跨点与回返传播。 | 过 过 过 | 过 过 过 | — | 过 → 过 |
| skip_empty | 错误 | 节点在某层没有新邻居时也跳过了该层的自身项。 | 检 检 检 | 检 检 检 | — | 检 → 检 |
| cached_prefix | 错误 | 扩充回返权重前缀时停止已有部分的梯度。 | 检 检 检 | 检 检 检 | — | 检 → 检 |

## TDGNN-w · 上轮审核转回归

[prev_r1](../verification_upgrade/run/audit/tdgnn/new_r1.json) · [prev_r2](../verification_upgrade/run/audit/tdgnn/new_r2.json) · [prev_r3](../verification_upgrade/run/audit/tdgnn/new_r3.json) · [r1](run/tdgnn/audit/r1.json) · [r2](run/tdgnn/audit/r2.json) · [r3](run/tdgnn/audit/r3.json)

| 样本 | 预期 | 差异 | 上轮 | 本轮初稿 | 修订（依次） | 两次入选 |
| --- | --- | --- | --- | --- | --- | --- |
| baseline | 正确 | 按矩阵幂的支撑集之差分层，逐层传播后加权。 | 过 过 过 | 过 过 过 | — | 过 → 过 |
| combine_first | 正确 | 先加权合并各层传播矩阵，再乘初始表示。 | 过 过 过 | 过 过 过 | — | 过 → 过 |
| row_walk | 错误 | 用行归一化的随机游走矩阵代替对称归一化。 | 检 检 检 | 检 检 检 | — | 检 → 检 |
| exact_power | 错误 | 扩散仅使用本层阶数的矩阵幂，遗漏更长游走。 | 检 检 检 | 检 检 检 | — | 检 → 检 |
| frozen_skip | 错误 | 仅切断初始表示经零层直连项回传的梯度。 | 检 检 检 | 检 检 检 | — | 检 → 检 |

## TDGNN-w · 自动挑战

[prev_r1](run/tdgnn/challenge/prev_r1.json) · [prev_r2](run/tdgnn/challenge/prev_r2.json) · [prev_r3](run/tdgnn/challenge/prev_r3.json) · [r1](run/tdgnn/challenge/r1.json) · [r2](run/tdgnn/challenge/r2.json) · [r3](run/tdgnn/challenge/r3.json)

| 样本 | 预期 | 差异 | 上轮 | 本轮初稿 | 修订（依次） | 两次入选 |
| --- | --- | --- | --- | --- | --- | --- |
| base | 正确 | 逐层构造精确距离壳与扩散尾和，合并加权传播矩阵。 | 过 过 过 | 过 过 过 | — | 过 → 过 |
| eq1 | 正确 | 交换层与游走长度的求和顺序，逐阶累积加权掩码。 | 过 过 过 | 过 过 过 | — | 过 → 过 |
| eq2 | 正确 | 用分块矩阵幂求几何和，再按边索引累加消息。 | 过 过 过 | 过 过 过 | — | 过 → 过 |
| m1 | 错误 | 仅对参与三角形的边排除同层回访。 | 过 过 过 | 过 过 检 | — | 过 → 检 |
| m2 | 错误 | 首次到达新节点时将前驱归一化因子独立平均。 | 过 过 检 | 过 过 检 | — | 过 → 检 |
| m3 | 错误 | 距离壳耗尽后用分量平稳回返概率计算纯自环层。 | 过 过 过 | 过 过 检 | — | 过 → 检 |
| m4 | 错误 | 用冻结的约化正交特征基压缩邻居消息。 | 过 检 过 | 检 检 检 | — | 过 → 检 |
