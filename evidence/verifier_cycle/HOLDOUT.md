# 新留出的质量审核

[四个样本文件的指纹](blind_commitments.json)在[选择程序前](https://github.com/dchhhhhhh/Paper2Agent/commit/a54a5cd)公开。两篇的程序和开发观察随后[一起冻结](https://github.com/dchhhhhhh/Paper2Agent/commit/5399c1a6b62d83f8ae0af27ff3c110d25c3945fc)。冻结后才开始独立标签审核，四组初始文件和生成记录的摘要也都核对一致。评判样本的模型看不到任何验证程序或得分。

## 行为改变不一定违反论文

第一版 SimVP A 组的 m3 把时序编码末层 7×7 分支由加改为减。B 组的 m3 用逐元素最大值代替最后的分支求和。两者的输出都发生了变化。但公开材料没有充分限定每条分支的确切合并系数。独立审核分别给出[证据不足](products/simvp/blind_a/0/judge.json)和[标签不成立](products/simvp/blind_b/0/judge.json)。[A 组](products/simvp/blind_a/0/quality.json)与[B 组](products/simvp/blind_b/0/quality.json)原始记录都保留。这两个初稿都不进入正式测试。修正请求只含材料、既有样本、复核意见和三组种子的数值自检。

两套 TDGNN-w 均直接通过。两组各有一个正确母版、两个等价实现和四个单错实现。[A 组](products/tdgnn/blind_a/0/quality.json)和[B 组](products/tdgnn/blind_b/0/quality.json)等价样本的最大归一化偏差均小于 4×10⁻¹⁶。两组都包括前向值保持一致、局部梯度发生变化的错误。A 组 m2 和 B 组 m3 采用了相近的扩散下界错误。八个错误实现不代表八种独立机制。

## 修复后的两组均达到资格条件

| 样本 | 独立复核与实际差异 | 归一化差异，三次测量 |
| --- | --- | --- |
| [A 组 m3](products/simvp/blind_a/1/judge.json) | 一个 7×7 的分组卷积读取全部 16 个通道，破坏配置所规定的四组独立性。 | [0.231、0.171、0.142](products/simvp/blind_a/1/quality.json) |
| [B 组 m3](products/simvp/blind_b/1/judge.json) | 在最后一层漏掉 3×3 分支，移除一个规定尺度。 | [0.468、0.219、0.421](products/simvp/blind_b/1/quality.json) |

两次修订都由独立模型完成，重新提交整份程序，样本描述也有调整。除 m3 以外，两个面板的另十个非母版样本在全部三组种子下的前向、梯度和尺度自检数值逐项相同。完整初稿供追溯，不重复计入分母。两组等价实现均满足阈值，两个 m4 的前向差异均为零而梯度差异明显。正式计分使用 SimVP 的版本 1 和 TDGNN-w 的版本 0。

两篇共计 28 个被测实现，其中 4 个母版、8 个等价写法和 16 个单错实现。两组视频均包含合并归一化，两组图均考查扩散下界。这些相似之处限制了可推广的范围。
