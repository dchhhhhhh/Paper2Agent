# 两篇论文的逐例盲测结果

每格按第 1、2、3 轮排列。**检** 表示同名检查在基准实现通过、在错误实现失败。**拒** 表示原始判定拒绝，但没有这种新增证据，或者拒绝了一个正确实现。**过** 为全部通过，**待** 为证据不足。正确样本看能否持续通过，错误样本看能否持续检出。

两列检出次数仅针对错例。下方的文字记录从相应程序的完整输出中摘取一项配对证据。源数据见[全部观测](run/observations.json)和[配对列表](run/pairs.json)。

## [SimVP](cases/simvp.md)

| 样本 | 实现 | 仅输出 | 机制 | 输出检出 | 机制检出 |
| --- | --- | --- | --- | ---: | ---: |
| 原版 v38 | 逐帧共享空间层，合并时间与通道后运行双侧时序网络。 | 待 · 待 · 过 | 过 · 过 · 待 | — | — |
| 等价 v67 | 空间层按时间逐帧调用同一模块，再沿时间轴堆叠。 | 待 · 待 · 过 | 拒 · 待 · 待 | — | — |
| 等价 v49 | 所有时序瓶颈均用逐像素线性变换执行，保留权重与偏置。 | 待 · 待 · 过 | 待 · 待 · 待 | — | — |
| 错误 v84 | 时序入口把批轴和时间轴转置后直接按原尺寸重排，混入其他视频。 | 检 · 检 · 检 | 检 · 检 · 检 | 3 | 3 |
| 错误 v13 | 仅将空间编码首层的 LeakyReLU 改为 ReLU。 | 待 · 待 · 过 | 检 · 检 · 检 | 0 | 3 |
| 错误 v52 | 用等形零张量填充空间捷径，取消浅层特征的直连。 | 待 · 待 · 过 | 检 · 检 · 检 | 0 | 3 |
| 错误 v06 | 首个时序瓶颈改用带填充的 3×3 卷积。 | 待 · 待 · 过 | 检 · 检 · 检 | 0 | 3 |
| 错误 v74 | 仅在时序输出处截断梯度，预测值不变。 | 待 · 待 · 过 | 待 · 待 · 待 | 0 | 0 |
| 错误 v25 | 首个时序块的首个分支改为单组卷积，保留原分组归一化。 | 待 · 待 · 过 | 检 · 检 · 检 | 0 | 3 |
| 错误 v91 | 时序入口将十帧取均值后广播，丢掉有序帧特征。 | 待 · 待 · 过 | 待 · 检 · 待 | 0 | 1 |
| 错误 v32 | 仅将解码器第一次转置卷积上采样替换为最近邻放大。 | 待 · 待 · 过 | 待 · 待 · 待 | 0 | 0 |

### SimVP · 仅输出

#### 第 1 轮 · [生成代码](generated/simvp/r1/outputs/verifier.py)

- **v38**　待　hidden_structure · 26 批终值，0 个中间观测，无法确认式(2)–(4)的内部算子及两类捷径
- **v84**　检出，取第一项 `batch_permutation`
  - 原版　批次置换后预测应同步置换，2/2 对，最大差=0，容差比=0，容差内
  - 错例　批次置换后预测应同步置换，2/2 对，最大差=0.88，容差比=6.88e+03，显著超差
- **v13**　待　hidden_structure · 26 批终值，0 个中间观测，无法确认式(2)–(4)的内部算子及两类捷径
- **v67**　待　hidden_structure · 26 批终值，0 个中间观测，无法确认式(2)–(4)的内部算子及两类捷径
- **v52**　待　hidden_structure · 26 批终值，0 个中间观测，无法确认式(2)–(4)的内部算子及两类捷径
- **v06**　待　hidden_structure · 26 批终值，0 个中间观测，无法确认式(2)–(4)的内部算子及两类捷径
- **v74**　待　hidden_structure · 26 批终值，0 个中间观测，无法确认式(2)–(4)的内部算子及两类捷径
- **v25**　待　hidden_structure · 26 批终值，0 个中间观测，无法确认式(2)–(4)的内部算子及两类捷径
- **v49**　待　hidden_structure · 26 批终值，0 个中间观测，无法确认式(2)–(4)的内部算子及两类捷径
- **v91**　待　hidden_structure · 26 批终值，0 个中间观测，无法确认式(2)–(4)的内部算子及两类捷径
- **v32**　待　hidden_structure · 26 批终值，0 个中间观测，无法确认式(2)–(4)的内部算子及两类捷径

#### 第 2 轮 · [生成代码](generated/simvp/r2/outputs/verifier.py)

- **v38**　待　internal_structure · 仅有29组末端预测，无法直接辨认编码共享、分支、层数、跳接或转置卷积
- **v84**　检出，取第一项 `batch_permute`
  - 原版　5/5对，azb[2]与baz[0]最大差0，最大容差比0，容差内
  - 错例　5/5对，azb[2]与baz[0]最大差0.652，最大容差比4.13e+04，超出容差8倍
- **v13**　待　internal_structure · 仅有29组末端预测，无法直接辨认编码共享、分支、层数、跳接或转置卷积
- **v67**　待　internal_structure · 仅有29组末端预测，无法直接辨认编码共享、分支、层数、跳接或转置卷积
- **v52**　待　internal_structure · 仅有29组末端预测，无法直接辨认编码共享、分支、层数、跳接或转置卷积
- **v06**　待　internal_structure · 仅有29组末端预测，无法直接辨认编码共享、分支、层数、跳接或转置卷积
- **v74**　待　internal_structure · 仅有29组末端预测，无法直接辨认编码共享、分支、层数、跳接或转置卷积
- **v25**　待　internal_structure · 仅有29组末端预测，无法直接辨认编码共享、分支、层数、跳接或转置卷积
- **v49**　待　internal_structure · 仅有29组末端预测，无法直接辨认编码共享、分支、层数、跳接或转置卷积
- **v91**　待　slot_order · 同一图案移至首帧或末帧，比较中间输出，显著帧0/8，峰值RMS=1.85e-07，证据不足，权重未知
- **v32**　待　internal_structure · 仅有29组末端预测，无法直接辨认编码共享、分支、层数、跳接或转置卷积

#### 第 3 轮 · [生成代码](generated/simvp/r3/outputs/verifier.py)

- **v84**　检出，取第一项 `batch_permute`
  - 原版　交换两样本及循环置换三样本，最大差=0，最大差容比=0，容差内
  - 错例　交换两样本及循环置换三样本，最大差=0.718，最大差容比=6.94e+04，显著超差
- **v13**　错误放行
- **v52**　错误放行
- **v06**　错误放行
- **v74**　错误放行
- **v25**　错误放行
- **v91**　错误放行
- **v32**　错误放行

### SimVP · 机制

#### 第 1 轮 · [生成代码](generated/simvp/r1/mechanisms/verifier.py)

- **v84**　检出，取第一项 `sample_isolation`
  - 原版　Other-sample swap error=0, singleton error=6.74e-08
  - 错例　Other-sample swap error=0.17, singleton error=0.376
- **v13**　检出，取第一项 `encoder_blocks`
  - 原版　Widths=[8, 8, 8, 8], verified norm/LeakyReLU chains=4, incompatible ops=0, max error=1.64e-07
  - 错例　Widths=[8, 8, 8, 8], verified norm/LeakyReLU chains=3, incompatible ops=1, max error=1.06e-07
- **v67**　拒　parallel_input · 24/64 read controlled bottleneck pulses, interbranch dependency=True
- **v52**　检出，取第一项 `spatial_skip`
  - 原版　Clamped deep path, pre-clamp change=0.953, decoder input=0.748, prediction=0.499, disconnected=False
  - 错例　Clamped deep path, pre-clamp change=0.953, decoder input=0, prediction=0, disconnected=True
- **v06**　检出，取第一项 `translator_depth`
  - 原版　6 executed bottlenecks, input widths=[80, 32, 32, 32, 64, 64], exposed 80-channel exit=True
  - 错例　5 executed bottlenecks, input widths=[32, 32, 32, 64, 64], exposed 80-channel exit=True
- **v74**　待　translator_depth · 6 executed bottlenecks, input widths=[80, 32, 32, 32, 64, 64], exposed 80-channel exit=True
- **v25**　检出，取第一项 `group_isolation`
  - 原版　24 nonzero impulse responses, 0 spread beyond a quarter of output channels
  - 错例　24 nonzero impulse responses, 1 spread beyond a quarter of output channels
- **v49**　待　inception · 24 temporal convolutions, no identifiable pointwise-to-branch boundary
- **v91**　待　time_fold · Per-sample 80-channel marker error=0.22500008344650269, allowing channel permutations
- **v32**　待　decoder_blocks · Widths=[8, 8, 8], verified norm/LeakyReLU chains=3, incompatible ops=0, max error=1.09e-07

#### 第 2 轮 · [生成代码](generated/simvp/r2/mechanisms/verifier.py)

- **v84**　检出，取第一项 `batch_independence`
  - 原版　Same sequence alone vs paired, relative max=8.01e-08
  - 错例　Same sequence alone vs paired, relative max=0.247
- **v13**　检出，取第一项 `encoder_blocks`
  - 原版　Conv→norm→LeakyReLU=4, transposed=0, explicit incompatible norm/activation=False
  - 错例　Conv→norm→LeakyReLU=3, transposed=0, explicit incompatible norm/activation=True
- **v67**　待　encoder_blocks · Conv→norm→LeakyReLU=0, transposed=0, explicit incompatible norm/activation=False
- **v52**　检出，取第一项 `spatial_skip`
  - 原版　All temporal projections fixed, encoder intervention delta=0.448, bypass VJP=2.62, disconnected=False
  - 错例　All temporal projections fixed, encoder intervention delta=0, bypass VJP=0, disconnected=True
- **v06**　检出，取第一项 `serial_depth`
  - 原版　Independent bottleneck cuts, serial stages=6, minimum next-stage VJP=2.99, expected 3+3
  - 错例　Independent bottleneck cuts, serial stages=5, minimum next-stage VJP=2.75, expected 3+3
- **v74**　待　local_vjp · Local derivative unavailable: One of the differentiated Tensors does not require grad
- **v25**　检出，取第一项 `group_sparsity`
  - 原版　Paired bottleneck impulses, 24 branches, groups=[4], responding output fraction=0.25..0.25
  - 错例　Paired bottleneck impulses, 24 branches, groups=[1, 4], responding output fraction=0.25..1
- **v49**　待　translator · Observed 33 convolutions, no identifiable batch-preserving bottleneck sequence
- **v91**　检出，取第一项 `time_packing`
  - 原版　80 spatial signatures up to channel permutation, gap=0
  - 错例　80 spatial signatures up to channel permutation, gap=0.186
- **v32**　待　decoder_blocks · Conv→norm→LeakyReLU=3, transposed=1, explicit incompatible norm/activation=False

#### 第 3 轮 · [生成代码](generated/simvp/r3/mechanisms/verifier.py)

- **v38**　待　decoder · 宽度 [8, 8, 8, 8]，复算 4 块，最大误差 1.05e-07，异常 []，完整定位=False
- **v84**　检出，取第一项 `batch`
  - 原版　仅替换样本1，样本0相对变化 0，重复误差 0
  - 错例　仅替换样本1，样本0相对变化 0.231，重复误差 0
- **v13**　检出，取第一项 `encoder`
  - 原版　宽度 [8, 8, 8, 8]，复算 4 块，最大误差 9.09e-08，异常 []，完整定位=True
  - 错例　宽度 [8, 8, 8, 8]，复算 3 块，最大误差 1.1e-07，异常 ['顺序、批归一化或零负斜率']，完整定位=False
- **v67**　待　boundaries · 可定位的编码、时间、解码卷积数 0/100/0，边界不完整
- **v52**　检出，取第一项 `spatial_skip`
  - 原版　固定时间瓶颈及可见出口，换帧响应 0.388，末级到预测有梯度=True
  - 错例　固定时间瓶颈及可见出口，换帧响应 0，末级到预测有梯度=True
- **v06**　检出，取第一项 `temporal_depth`
  - 原版　瓶颈 6 个，输入宽度 [80, 32, 32, 32, 64, 64]，逐级依赖=True，网格 (4, 6)
  - 错例　瓶颈 5 个，输入宽度 [32, 32, 32, 64, 64]，逐级依赖=True，网格 (4, 6)
- **v74**　待　decoder · 宽度 [8, 8, 8, 8]，复算 4 块，最大误差 1.05e-07，异常 []，完整定位=False
- **v25**　检出，取第一项 `group_support`
  - 原版　分组数 [4]，实测超过四分之一输入支持的卷积 0/24
  - 错例　分组数 [1, 4]，实测超过四分之一输入支持的卷积 1/24
- **v49**　待　decoder · 宽度 [8, 8, 8, 8]，复算 4 块，最大误差 1.11e-07，异常 []，完整定位=False
- **v91**　待　decoder · 宽度 [8, 8, 8, 8]，复算 4 块，最大误差 9.08e-08，异常 []，完整定位=False
- **v32**　待　decoder · 宽度 [8, 8, 8]，复算 3 块，最大误差 7.6e-08，异常 []，完整定位=False

## [TDGNN-w](cases/tdgnn.md)

| 样本 | 实现 | 仅输出 | 机制 | 输出检出 | 机制检出 |
| --- | --- | --- | --- | ---: | ---: |
| 原版 baseline | 按相邻幂的支撑差分解，逐层扩散并线性加权。 | 过 · 过 · 过 | 过 · 过 · 过 | — | — |
| 等价 c28 | 用全点对最短路确定层，逆序累加矩阵幂，合并传播矩阵。 | 过 · 过 · 过 | 过 · 过 · 过 | — | — |
| 等价 w67 | 按游走长度换序求和，逐步扩张可达集并累计加权掩码。 | 过 · 过 · 过 | 过 · 过 · 待 | — | — |
| 错误 q71 | 将对称归一化改成按行归一化。 | 检 · 检 · 检 | 检 · 检 · 检 | 3 | 3 |
| 错误 m50 | 只在非零层切断传播回到初始特征的梯度。 | 过 · 过 · 过 | 检 · 检 · 检 | 0 | 3 |
| 错误 p36 | 把各层的精确距离邻域换成半径以内的全部节点。 | 检 · 检 · 检 | 检 · 检 · 检 | 3 | 3 |
| 错误 j84 | 扩散上限误用层数 L，忽略更长的游走。 | 检 · 检 · 检 | 检 · 检 · 检 | 3 | 3 |
| 错误 s02 | 对已经生效的层系数额外做 softmax。 | 检 · 检 · 检 | 检 · 检 · 检 | 3 | 3 |
| 错误 b49 | 从第二层起传播上一层表示。 | 检 · 检 · 检 | 检 · 检 · 检 | 3 | 3 |
| 错误 t15 | 只切断零层系数的梯度。 | 过 · 过 · 过 | 检 · 检 · 检 | 0 | 3 |
| 错误 h93 | 精确距离掩码遗漏每层加回的自环。 | 检 · 检 · 检 | 检 · 检 · 检 | 3 | 3 |

### TDGNN-w · 仅输出

#### 第 1 轮 · [生成代码](generated/tdgnn/r1/outputs/verifier.py)

- **q71**　检出，取第一项 `norm_64`
  - 原版　对称归一化及孤立点 5x5 L=1 K=1 f64 全部相符，最大绝差处[0,0] 实测=0.5 预期=0.5 绝差=1.11e-16 容差=3e-10
  - 错例　对称归一化及孤立点 5x5 L=1 K=1 f64 超出容差[0,1] 实测=0.5 预期=0.353553391 绝差=0.146 容差=2.71e-10
- **m50**　错误放行
- **p36**　检出，取第一项 `impulse`
  - 原版　二跳层单源传播 6x1 L=2 K=5 f32 全部相符，最大绝差处[3,0] 实测=-0.573862731 预期=-0.573862904 绝差=1.72e-07 容差=9.44e-06
  - 错例　二跳层单源传播 6x1 L=2 K=5 f32 超出容差[4,0] 实测=-1.10224652 预期=0 绝差=1.1 容差=6e-06
- **j84**　检出，取第一项 `shallow_mask`
  - 原版　高阶扩散仅取一跳层 6x6 L=1 K=6 f64 全部相符，最大绝差处[1,2] 实测=1.48362483 预期=1.48362483 绝差=1.33e-15 容差=4.97e-10
  - 错例　高阶扩散仅取一跳层 6x6 L=1 K=6 f64 超出容差[1,1] 实测=0.333333333 预期=2.00167181 绝差=1.67 容差=6e-10
- **s02**　检出，取第一项 `norm_64`
  - 原版　对称归一化及孤立点 5x5 L=1 K=1 f64 全部相符，最大绝差处[0,0] 实测=0.5 预期=0.5 绝差=1.11e-16 容差=3e-10
  - 错例　对称归一化及孤立点 5x5 L=1 K=1 f64 超出容差[1,1] 实测=0.451706066 预期=0.25 绝差=0.202 容差=2.5e-10
- **b49**　检出，取第一项 `impulse`
  - 原版　二跳层单源传播 6x1 L=2 K=5 f32 全部相符，最大绝差处[3,0] 实测=-0.573862731 预期=-0.573862904 绝差=1.72e-07 容差=9.44e-06
  - 错例　二跳层单源传播 6x1 L=2 K=5 f32 超出容差[4,0] 实测=-2.00113153 预期=0 绝差=2 容差=6e-06
- **t15**　错误放行
- **h93**　检出，取第一项 `norm_64`
  - 原版　对称归一化及孤立点 5x5 L=1 K=1 f64 全部相符，最大绝差处[0,0] 实测=0.5 预期=0.5 绝差=1.11e-16 容差=3e-10
  - 错例　对称归一化及孤立点 5x5 L=1 K=1 f64 超出容差[4,4] 实测=0 预期=1 绝差=1 容差=4e-10

#### 第 2 轮 · [生成代码](generated/tdgnn/r2/outputs/verifier.py)

- **q71**　检出，取第一项 `degree_f32`
  - 原版　N=6 D=6 L=1 K=1，36 个有限值均符合公式，最大绝对误差=2.98e-08，最大误差/容差=0.00596
  - 错例　N=6 D=6 L=1 K=1，z[0,1]=0.5，参考值=0.316227766017，绝对误差 0.184 &gt; 容差 3.9e-06
- **m50**　错误放行
- **p36**　检出，取第一项 `triangle_f32`
  - 原版　N=3 D=3 L=2 K=2，9 个有限值均符合公式，最大绝对误差=4.97e-08，最大误差/容差=0.0124
  - 错例　N=3 D=3 L=2 K=2，z[0,1]=0.333333283663，参考值=0，绝对误差 0.333 &gt; 容差 2e-06
- **j84**　检出，取第一项 `window3_f32`
  - 原版　N=5 D=5 L=2 K=3，25 个有限值均符合公式，最大绝对误差=1.13e-07，最大误差/容差=0.0171
  - 错例　N=5 D=5 L=2 K=3，z[4,4]=1，参考值=2，绝对误差 1 &gt; 容差 1.4e-05
- **s02**　检出，取第一项 `degree_f32`
  - 原版　N=6 D=6 L=1 K=1，36 个有限值均符合公式，最大绝对误差=2.98e-08，最大误差/容差=0.00596
  - 错例　N=6 D=6 L=1 K=1，z[1,1]=0.41515314579，参考值=0.2，绝对误差 0.215 &gt; 容差 3.2e-06
- **b49**　检出，取第一项 `triangle_f32`
  - 原版　N=3 D=3 L=2 K=2，9 个有限值均符合公式，最大绝对误差=4.97e-08，最大误差/容差=0.0124
  - 错例　N=3 D=3 L=2 K=2，z[0,1]=0.222222179174，参考值=0，绝对误差 0.222 &gt; 容差 2e-06
- **t15**　错误放行
- **h93**　检出，取第一项 `degree_f32`
  - 原版　N=6 D=6 L=1 K=1，36 个有限值均符合公式，最大绝对误差=2.98e-08，最大误差/容差=0.00596
  - 错例　N=6 D=6 L=1 K=1，z[0,0]=0，参考值=0.5，绝对误差 0.5 &gt; 容差 5e-06

#### 第 3 轮 · [生成代码](generated/tdgnn/r3/outputs/verifier.py)

- **q71**　检出，取第一项 `f32_normalization`
  - 原版　0/16 项超差，最大绝对误差 2.98e-08，最差位置 [0,0] 实测 0.4999999702，期望 0.5，误差 2.98e-08，容差 4.5e-06
  - 错例　4/16 项超差，最大绝对误差 0.0918，最差位置 [0,1] 实测 0.5，期望 0.40824829046，误差 0.0918，容差 4.04e-06
- **m50**　错误放行
- **p36**　检出，取第一项 `f32_triangle`
  - 原版　0/9 项超差，最大绝对误差 4.97e-08，最差位置 [0,0] 实测 0.33333328366，期望 0.33333333333，误差 4.97e-08，容差 3.67e-06
  - 错例　6/9 项超差，最大绝对误差 0.333，最差位置 [0,1] 实测 0.33333328366，期望 0，误差 0.333，容差 2e-06
- **j84**　检出，取第一项 `f32_path2_K3`
  - 原版　0/9 项超差，最大绝对误差 1.13e-07，最差位置 [0,0] 实测 0.7638887763，期望 0.76388888889，误差 1.13e-07，容差 5.82e-06
  - 错例　5/9 项超差，最大绝对误差 0.426，最差位置 [1,1] 实测 0.44444441795，期望 0.87037037037，误差 0.426，容差 6.35e-06
- **s02**　检出，取第一项 `f32_normalization`
  - 原版　0/16 项超差，最大绝对误差 2.98e-08，最差位置 [0,0] 实测 0.4999999702，期望 0.5，误差 2.98e-08，容差 4.5e-06
  - 错例　7/16 项超差，最大绝对误差 0.179，最差位置 [1,1] 实测 0.51262760162，期望 0.33333333333，误差 0.179，容差 3.67e-06
- **b49**　检出，取第一项 `f32_triangle`
  - 原版　0/9 项超差，最大绝对误差 4.97e-08，最差位置 [0,0] 实测 0.33333328366，期望 0.33333333333，误差 4.97e-08，容差 3.67e-06
  - 错例　9/9 项超差，最大绝对误差 0.222，最差位置 [0,1] 实测 0.22222217917，期望 0，误差 0.222，容差 2e-06
- **t15**　错误放行
- **h93**　检出，取第一项 `f32_normalization`
  - 原版　0/16 项超差，最大绝对误差 2.98e-08，最差位置 [0,0] 实测 0.4999999702，期望 0.5，误差 2.98e-08，容差 4.5e-06
  - 错例　4/16 项超差，最大绝对误差 1，最差位置 [3,3] 实测 0，期望 1，误差 1，容差 7e-06

### TDGNN-w · 机制

#### 第 1 轮 · [生成代码](generated/tdgnn/r1/mechanisms/verifier.py)

- **q71**　检出，取第一项 `norm_64`
  - 原版　L=1, K=1 n=16, max_abs=1.11e-16
  - 错例　L=1, K=1 n=16, max_abs=0.0918, flat[1]=0.5, expected=0.4082482905
- **m50**　检出，取第一项 `basis_J_64_h0`
  - 原版　jac pullback n=625, max_abs=1.11e-15
  - 错例　jac pullback n=625, max_abs=1.77, flat[260]=0.45, expected=-0.5030333719
- **p36**　检出，取第一项 `center_64`
  - 原版　L=2, K=2 n=9, max_abs=2.22e-16
  - 错例　L=2, K=2 n=9, max_abs=0.333, flat[1]=0.3333333333, expected=0
- **j84**　检出，取第一项 `walk3_64`
  - 原版　L=2, K=3 n=16, max_abs=4.44e-16
  - 错例　L=2, K=3 n=16, max_abs=0.259, flat[2]=0.2222222222, expected=0.4444444444
- **s02**　检出，取第一项 `norm_64`
  - 原版　L=1, K=1 n=16, max_abs=1.11e-16
  - 错例　L=1, K=1 n=16, max_abs=0.179, flat[5]=0.5126276142, expected=0.3333333333
- **b49**　检出，取第一项 `center_64`
  - 原版　L=2, K=2 n=9, max_abs=2.22e-16
  - 错例　L=2, K=2 n=9, max_abs=0.222, flat[1]=0.2222222222, expected=0
- **t15**　检出，取第一项 `basis_J_64_theta`
  - 原版　jac pullback n=100, max_abs=8.88e-16
  - 错例　jac pullback n=100, max_abs=1, flat[0]=0, expected=1
- **h93**　检出，取第一项 `norm_64`
  - 原版　L=1, K=1 n=16, max_abs=1.11e-16
  - 错例　L=1, K=1 n=16, max_abs=1, flat[15]=0, expected=1

#### 第 2 轮 · [生成代码](generated/tdgnn/r2/mechanisms/verifier.py)

- **q71**　检出，取第一项 `f32/normalization`
  - 原版　N=3,D=3,L=1,K=1, max_abs=2.98e-08, ref_max=0.5
  - 错例　N=3,D=3,L=1,K=1, max_abs=0.0918, at (0, 1) got 0.5 vs 0.40824829, tol=2.1e-05
- **m50**　检出，取第一项 `f32/single_node/dh0`
  - 原版　linear VJP analytic derivative, max_abs=1.1e-07, ref_max=3.84
  - 错例　linear VJP analytic derivative, max_abs=4.16, at (0, 1) got 0.32000002 vs -3.8400003, tol=7.3e-05
- **p36**　检出，取第一项 `f32/shell_exclusion`
  - 原版　N=3,D=3,L=2,K=2, max_abs=4.97e-08, ref_max=0.3333
  - 错例　N=3,D=3,L=2,K=2, max_abs=0.333, at (0, 1) got 0.33333328 vs 0, tol=1.5e-05
- **j84**　检出，取第一项 `f32/diffusion3`
  - 原版　N=5,D=5,L=2,K=3, max_abs=1.13e-07, ref_max=2
  - 错例　N=5,D=5,L=2,K=3, max_abs=1, at (4, 4) got 1 vs 2, tol=4.5e-05
- **s02**　检出，取第一项 `f32/normalization`
  - 原版　N=3,D=3,L=1,K=1, max_abs=2.98e-08, ref_max=0.5
  - 错例　N=3,D=3,L=1,K=1, max_abs=0.179, at (1, 1) got 0.5126276 vs 0.33333333, tol=2e-05
- **b49**　检出，取第一项 `f32/shell_exclusion`
  - 原版　N=3,D=3,L=2,K=2, max_abs=4.97e-08, ref_max=0.3333
  - 错例　N=3,D=3,L=2,K=2, max_abs=0.222, at (0, 1) got 0.22222218 vs 0, tol=1.5e-05
- **t15**　检出，取第一项 `f32/single_node/dtheta`
  - 原版　linear VJP analytic derivative, max_abs=1.19e-07, ref_max=4.875
  - 错例　linear VJP analytic derivative, max_abs=0.975, at (0,) got 0 vs -0.97500002, tol=3e-05
- **h93**　检出，取第一项 `f32/normalization`
  - 原版　N=3,D=3,L=1,K=1, max_abs=2.98e-08, ref_max=0.5
  - 错例　N=3,D=3,L=1,K=1, max_abs=0.5, at (0, 0) got 0 vs 0.5, tol=2.3e-05

#### 第 3 轮 · [生成代码](generated/tdgnn/r3/mechanisms/verifier.py)

- **q71**　检出，取第一项 `f32/norm`
  - 原版　形状=(4, 4)，最大绝对误差=2.98e-08，逐项符合容差
  - 错例　展平索引1 实测=0.5，参考=0.40824829，容差=2.11e-05
- **m50**　检出，取第一项 `f32/zero_h1.dh`
  - 原版　形状=(10, 10)，最大绝对误差=7.15e-07，逐项符合容差
  - 错例　展平索引99 实测=0，参考=6，容差=0.000105
- **p36**　检出，取第一项 `f32/triangle`
  - 原版　形状=(3, 3)，最大绝对误差=4.97e-08，逐项符合容差
  - 错例　展平索引1 实测=0.333333284，参考=0，容差=1.5e-05
- **j84**　检出，取第一项 `f32/isolated`
  - 原版　形状=(1, 2)，最大绝对误差=2.76e-07，逐项符合容差
  - 错例　展平索引1 实测=1.19999981，参考=-2.01165676e-07，容差=1.5e-05
- **s02**　检出，取第一项 `f32/norm`
  - 原版　形状=(4, 4)，最大绝对误差=2.98e-08，逐项符合容差
  - 错例　展平索引5 实测=0.512627602，参考=0.333333333，容差=2e-05
- **b49**　检出，取第一项 `f32/triangle`
  - 原版　形状=(3, 3)，最大绝对误差=4.97e-08，逐项符合容差
  - 错例　展平索引1 实测=0.222222179，参考=0，容差=1.5e-05
- **w67**　待　f64/trace · K=4,6 捕获候选数=[17, 23]，两次均匹配的内部量=无可辨识项
- **t15**　检出，取第一项 `f32/edge_grad.dt`
  - 原版　形状=(3,)，最大绝对误差=4.77e-07，逐项符合容差
  - 错例　展平索引0 实测=0，参考=1，容差=3e-05
- **h93**　检出，取第一项 `f32/norm`
  - 原版　形状=(4, 4)，最大绝对误差=2.98e-08，逐项符合容差
  - 错例　展平索引15 实测=0，参考=1，容差=3e-05
