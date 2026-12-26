# 证据检索对照方案

本次要回答的问题是，给定一篇英文论文和一个复现问题，使用预训练 Transformer 对一组已有候选段重排，能否让支持该问题的原文更常进入读者看到的前三段。只评估证据定位。不开启生成式模型、代码修复、训练或选模，也不使用课程任务的参考代码与测试指标。

## 主对照

- 使用 [QASPER v0.3](https://allenai.org/data/qasper) 开发集的全部 281 篇论文、1,005 个问题。只读取开发集 JSON。文档候选为非空正文段落，按文章原顺序去重，不额外插入标题、摘要、表格和图片。问题为原始英文问题。评估者先核对过数据格式和段落数量，尚未计算排名。
- A 为单篇内 BM25，k1=1.2，b=0.75。B 对 A 的前 12 段用 [MiniLM-L6 交叉编码器](https://huggingface.co/cross-encoder/ms-marco-MiniLM-L6-v2/tree/233902d25c440f23af6f7d6e94d2946bac0bee0a)进行重排。两组都只展示前 3 段。按相同规则解开并列。固定 CPU 量化版本、分词和候选数。两组接收相同文本，重排时较长段落按模型的 512 词元上限截断，保留问题。
- 主指标为前三段任一命中。若至少一位标注者的可回答记录含能定位到正文的证据，纳入分母。对同一问题取全部可定位正文证据的并集。按 Unicode NFKC 和空白规范化后整段匹配，同一内容不重复计分。没有可定位正文的题目单列，不能据此给出无答案判断。评分程序只在检索后读取答案与证据。
- 更严格的第二项检查要求前三段覆盖至少一位标注者给出的整套证据。仅当存在非空且每条证据均可完整匹配正文的一套标注时纳入。报告候选上限、改善与退步的配对数、按论文等权差，以及按论文成组重采样的 95% 区间（种子 20261226，2,000 次）。区间为描述性分析。
- 这项开发集实验衡量跨论文检索，不能推断生成代码的正确率、端到端复现率或成本。QASPER 与课程测评集分开报告。

## 已知项目案例

用四张现有 v2 卡和本地 PDF，分别检查下面四个问题。问题由人根据已公开案例编写，已知道目标锚点，属于演示和回归测试。问题与标签只放在评估侧，不能写入检索器的运行逻辑。检索前将每页按 130 个空白分隔的词切片，步长 96，跨页不拼接。判定目标短语是否位于同一个候选的指定页。其他页也可能支持同一判断。

| 卡 | 问题 | 归档证据 |
| --- | --- | --- |
| forecast | In iTransformer, how does self-attention compute correlations and which tokens interact? | 第 5 页，between paired variate tokens |
| dkd | How does DKD separate the components of the distillation loss and weight their contributions? | 第 5 页，in a decoupled formulation |
| simvp | How is the Inception module in the SimVP translator constructed and how are its convolutions organized? | 第 4 页，module consists of a bottleneck |
| tdgnn | How does TDGNN-w combine the representations of different layers compared with TDGNN-s? | 第 5 页，to assign learnable weights |

本轮不在观察排名后调整问题、权重或窗口。既有证据来自 iTransformer、DKD 的首轮机制抽取以及 SimVP、TDGNN-w 的迁移实验 r1。
