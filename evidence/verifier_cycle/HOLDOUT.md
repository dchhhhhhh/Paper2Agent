# 新留出的质量审核

[四个样本文件的指纹](blind_commitments.json)在[选择程序前](https://github.com/dchhhhhhh/Paper2Agent/commit/a54a5cd)公开。两篇的程序和开发观察随后[一起冻结](https://github.com/dchhhhhhh/Paper2Agent/commit/5399c1a6b62d83f8ae0af27ff3c110d25c3945fc)。冻结后才开始独立标签审核，四组初始文件和生成记录的摘要也都核对一致。评判样本的模型看不到任何验证程序或得分。

## 行为改变不一定违反论文

第一版 SimVP A 组的 m3 把时序编码末层 7×7 分支由加改为减。B 组的 m3 用逐元素最大值代替最后的分支求和。两者的输出都发生了变化。但公开材料没有充分限定每条分支的确切合并系数。独立审核分别给出[证据不足](products/simvp/blind_a/0/judge.json)和[标签不成立](products/simvp/blind_b/0/judge.json)。[A 组](products/simvp/blind_a/0/quality.json)与[B 组](products/simvp/blind_b/0/quality.json)原始记录都保留。这两个初稿都不进入正式测试。修正请求只含材料、既有样本、复核意见和三组种子的数值自检。

两套 TDGNN-w 均直接通过。两组各有一个正确母版、两个等价实现和四个单错实现。[A 组](products/tdgnn/blind_a/0/quality.json)和[B 组](products/tdgnn/blind_b/0/quality.json)等价样本的最大归一化偏差均小于 4×10⁻¹⁶。两组都包括前向值保持一致、局部梯度发生变化的错误。A 组 m2 和 B 组 m3 采用了相近的扩散下界错误。八个错误实现不代表八种独立机制。
