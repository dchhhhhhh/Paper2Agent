# 新组中，哪些证据直接指向了被修改的关系

以下是根据[事先登记的分级](INTERPRETATION.md)对已冻结结果的阅读。每行对应一个错例。分级是报告撰写者对原始证据的判断，独立于程序的自动判分。原始判分见[逐例表](MATRIX.md)。
记录链接依次给出母版、相近对照与错例。m4 只有一个正确参照。所有检出项的原文见[证据摘录](support.json)。

## SimVP

| 程序 | 有独立改写对照的严格检出 | 直接 | 间接 | 不足 |
| --- | --- | --- | --- | --- |
| old | 0/3 | 1 | 0 | 3 |
| u1 | 0/3 | 1 | 0 | 3 |

| 程序 | 记录 | 证据 | 引用的区分项 | 能说明什么 |
| --- | --- | --- | --- | --- |
| old | [base](run/simvp/fresh/old.json#L23) · [eq1](run/simvp/fresh/old.json#L123) · [m1](run/simvp/fresh/old.json#L323) | 不足 | 无 | 浅层跳连检查在 eq1 过、m1 拒，但 eq1 同时被编码器检查误拒，严格计分不成立。 |
| old | [base](run/simvp/fresh/old.json#L23) · [eq2](run/simvp/fresh/old.json#L223) · [m2](run/simvp/fresh/old.json#L423) | 不足 | 无 | eq2 和 m2 都以只见 11×11 核为由拒绝。该项不能证明组轴与尺度轴发生错换。 |
| old | [base](run/simvp/fresh/old.json#L23) · [eq2](run/simvp/fresh/old.json#L223) · [m3](run/simvp/fresh/old.json#L523) | 不足 | 无 | 正确融合与将加号改成减号的实现都被卷积核外形检查拒绝。没有测出错误符号。 |
| old | [base](run/simvp/fresh/old.json#L23) · [m4](run/simvp/fresh/old.json#L623) | 直接 | parameter_vjp | 发现 1 个参数张量缺失梯度，自动微分为 0，中心差分在两次投影分别约为 −0.122 和 0.358，直接支持参数梯度截断。没有给出具体权重名。 |
| u1 | [base](run/simvp/fresh/u1.json#L34) · [eq1](run/simvp/fresh/u1.json#L134) · [m1](run/simvp/fresh/u1.json#L334) | 不足 | 无 | 单项能识别跳连断路。对照 eq1 却被编码器的层级判断退回，无法得到完整通过的相近正确版本。 |
| u1 | [base](run/simvp/fresh/u1.json#L34) · [eq2](run/simvp/fresh/u1.json#L234) · [m2](run/simvp/fresh/u1.json#L434) | 不足 | 无 | 混合入口确实把同组的四个尺度换成了同尺度的四个组。eq2 已通过这一项，但时间恢复检查仍待核，严格计分不成立。 |
| u1 | [base](run/simvp/fresh/u1.json#L34) · [eq2](run/simvp/fresh/u1.json#L234) · [m3](run/simvp/fresh/u1.json#L534) | 不足 | 无 | 两边都保持 7,680 个坐标且全部分支有响应。时间恢复在两边都待核。没有一条检查明确区分相加与相减。 |
| u1 | [base](run/simvp/fresh/u1.json#L34) · [m4](run/simvp/fresh/u1.json#L634) | 直接 | parameter_vjp | 1 个活动参数张量缺失梯度。两组投影自动微分都为 0，中心差分分别约 0.067 与 0.318，复测噪声 0.00018。可判定出现参数梯度断路，未定位到具体权重名。 |

## TDGNN-w

| 程序 | 有独立改写对照的严格检出 | 直接 | 间接 | 不足 |
| --- | --- | --- | --- | --- |
| old | 3/3 | 3 | 1 | 0 |

| 程序 | 记录 | 证据 | 引用的区分项 | 能说明什么 |
| --- | --- | --- | --- | --- |
| old | [base](run/tdgnn/fresh/old.json#L23) · [eq1](run/tdgnn/fresh/old.json#L73) · [m1](run/tdgnn/fresh/old.json#L173) | 直接 | aggregation、shells | 只开零层时应原样保留输入，实测一项为 2.8596，期望 0.02892。只开第一层时支持集又有缺项与越界，能直接证实层与系数的对应被破坏。单凭这两项不能反推出代码里的偏移量。 |
| old | [base](run/tdgnn/fresh/old.json#L23) · [eq2](run/tdgnn/fresh/old.json#L123) · [m2](run/tdgnn/fresh/old.json#L223) | 间接 | shells、normalization | 位置 (1,0) 的消息应为 1.01389，实测为 0，同一层有 8 项丢失。报告未追踪同一条反向消息的实际落点，无法区分错投和丢弃。 |
| old | [base](run/tdgnn/fresh/old.json#L23) · [eq2](run/tdgnn/fresh/old.json#L123) · [m3](run/tdgnn/fresh/old.json#L273) | 直接 | normalization、diffusion | 只开一层且 K=1 时对角的唯一一阶项应为 1，实测 0。令层号与 K 同为 10，也测到对角缺项，直接验证尾和所需的起始阶。 |
| old | [base](run/tdgnn/fresh/old.json#L23) · [m4](run/tdgnn/fresh/old.json#L323) | 直接 | grad_theta | 零层系数的导数应为输入特征与上游梯度的内积。两次实测均为 0，对照约为 −40.35。该项直接检查被切断的导数。 |
