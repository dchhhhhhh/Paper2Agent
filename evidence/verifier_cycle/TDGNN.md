# TDGNN-w 开发结果与程序选择

三个候选在原始回归、上轮留出和上轮审核上均正确处理全部 21 个实现。这 21 个实现中有 14 个错例。新的自动挑战组把三者区分开来。

| 生成顺序 | 原始回归检出 | 上轮留出检出 | 上轮审核检出 | 新挑战检出 | 四组合计正确放行 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 第 1 份 | 8/8 | 3/3 | 3/3 | 1/4 | 10/10 |
| 第 2 份 | 8/8 | 3/3 | 3/3 | 1/4 | 10/10 |
| 第 3 份 | 8/8 | 3/3 | 3/3 | 4/4 | 10/10 |

独立生成的[挑战实现](products/tdgnn/challenge/0/subjects.py)通过了[数学复核](products/tdgnn/challenge/0/judge.json)与[数值自检](products/tdgnn/challenge/0/quality.json)。旧三份程序在相同四个错例上分别检出 [0 个](run/tdgnn/challenge/prev_r1.json)、[1 个](run/tdgnn/challenge/prev_r2.json)、[1 个](run/tdgnn/challenge/prev_r3.json)。上次选用的第一份程序放行了所有四个错例。

新[第一份](run/tdgnn/challenge/r1.json)与[第二份](run/tdgnn/challenge/r2.json)都只能抓住输入梯度发生变化的情形。[第三份](run/tdgnn/challenge/r3.json)还识别了奇环中多算的同层边、混用不等前驱归一化权重、过早用平稳值替代有限步回返权重。其[生成代码](products/tdgnn/r3/0/verifier.py)包含多路径网格、不同连通分量和不同特征宽度。在首个错例中，六节点图的三阶传播支持与参考不符。在第四个错例中，六节点七维特征的前向可保持一致，初始特征梯度与解析值冲突。

第三份在开发阶段满足全部审核条件，按既定规则入选，无需额外修订。自动挑战组参与了选择，不能从本表估计入选程序遇到未知实现时的准确率。运行 `python -B -X utf8 -m evidence.verifier_cycle.assess --task tdgnn` 可重新计算选择结果。
