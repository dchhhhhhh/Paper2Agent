# 检索进步能否归因于跨段落注意力

**核对方法时**，可选[方法优先目录](FOCUS_RESULTS.md)。四篇课程论文的总词数与分章等距相同，参考覆盖从 10/20 升至 14/20，另外 5 个位置的覆盖从 4 个降至 2 个。默认仍保留分章等距。

**没有具体问题时**，另看[每篇只选 15 段的初读实验](FIRST_RESULTS.md)。限制总词数后，公开开发集的完整覆盖从 290/800 增至 460/800。同一模型却漏掉了四篇课程论文的 20 条参考短语。工作台在材料核对后提供“初读论文”，保留分章等距作为默认方案。

[章节权重的补充对照](BIAS_RESULTS.md)显示，在公开开发集按题型调整章节得分，前三段任一命中从 587 降到 585，完整覆盖从 413 增到 420。四篇课程论文的原文覆盖下降，继续保留全文排序与分章浏览。

在 [QASPER](https://aclanthology.org/2021.naacl-main.365/) 的公开开发集上，给每题展示三段原文，至少命中一处标注的问题由 518/888 增至 587/888，完整覆盖一套标注的由 370/800 增至 413/800。扩大候选范围、学习如何组合相关性与位置等信息都有帮助。把段落加权改成等权平均后，两批论文的任一命中数都没有变化。课程论文上的结果也更参差。

从[本机工作台](http://127.0.0.1:8765/#research/quality/retrieval)可查看成对的结果及原文位置。这里只衡量能否找到对应段落。能否正确提取公式、生成可训练的实现，仍由[另一组实验](../README.md)检查。本次只训练了小型排序网络，未更新语言模型或 MiniLM。

## 从哪一步开始改善

A 为 BM25 关键词，B 为旧的 12 段候选再用 MiniLM 重排，C 为全部候选用 MiniLM 重排。D 在 C 的相同候选上，使用学习到的段落得分校正。D12 用同一个 D，只允许在 A 的 12 个候选里选择。任一命中只需包含一条可定位证据，完整覆盖要求至少一套非空、完整可定位的证据全部在前三段中。

| 数据与指标 | A | B | C | D | D12 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 内部确认 · 任一命中 / 405 | 181 | 220 | 229 | 243 | 228 |
| 内部确认 · 完整覆盖 / 371 | 123 | 165 | 171 | 185 | 173 |
| 公开开发 · 任一命中 / 888 | 442 | 518 | 555 | 587 | 548 |
| 公开开发 · 完整覆盖 / 800 | 298 | 370 | 394 | 413 | 382 |

- **扩大搜索范围。** 开发集需要评分的问题和段落组合从 12,031 增至 46,287。在前 12 段里有 178/888 题完全没有可定位的标注。C 相对 B 净增 37 题。更高的计算量和更多的候选同时发生。
- **学习排序。** 在相同的全部候选上，D 相对 C 新命中 66 题、丢失 34 题，净增 32 题，即 3.60 个百分点。按论文分组重采样的描述性 95% 区间为 1.59 至 5.63 个百分点。完整覆盖净增 19 题。D12 的候选仍然依赖全文统计，不能把它当作只运行 12 次交叉编码的节省方案。
- **合起来看。** 开发集 D 相对 B 新增 105 题、丢失 36 题，从 58.33% 升到 66.10%，增加 7.77 个百分点，区间为 5.26 至 10.47。完整覆盖从 46.25% 升到约 51.63%，新增 75 题、丢失 32 题。确认集 D 相对 B 则新增 41 题、丢失 18 题，命中率由 54.32% 升至 60.00%。按[事前判据](METHOD.md)，推荐在类似英文问答资料上试用 D，保留查看原始排名的方式。

[确认逐题排名](confirm.jsonl) · [确认汇总](confirm-scores.json) · [开发逐题排名](dev.jsonl) · [开发汇总](dev-scores.json)

## 同样的训练，换掉注意力会怎样

[四组固定方案](ABLATION.md)中，前三种共享输入、初始化、训练顺序和 8 轮训练。全文等权平均用所有未填充段落的均值替代可学习权重，只读本段用自身值向量。两者均保留非线性变换以及相邻段落的得分特征。线性组使用选型时确定的 4 轮。

| 方式 | 确认命中 / 405 | 确认完整 / 371 | 开发命中 / 888 | 开发完整 / 800 |
| --- | ---: | ---: | ---: | ---: |
| D 学习段落权重 | 243 | 185 | 587 | 413 |
| U 等权平均 | 243 | 184 | 587 | 415 |
| S 只读本段 | 241 | 181 | 589 | 414 |
| L 线性校正 | 234 | 178 | 577 | 411 |

开发集上 D 相对 U 改对 10 题、改错 10 题，命中率差值的区间为 −1.01 至 +1.05 个百分点。D 比 S 少命中 2 题，比 L 多命中 10 题。内部确认集上的差异也很小。不能由此认定学到的跨段权重有稳定增益，也不能断言这些架构等效。仍使用预先选中的 D，不因看过评估结果而改选 S。

[确认对照](controls-confirm-scores.json) · [开发对照](controls-dev-scores.json) · [拟合与复算](ablation.py) · [两处记录读回问题及处理](REPLAY.md)

## 迁移到课程里的四篇论文

沿用[已有问题](../../paper_search/README.md)和 20 条存档的原文短语。每篇提 5 个通用问题，使用 15 个展示位置。每条计分要求在指定页的一段内完整出现短语。短语来自此前的模型提取，不能当作全部正确证据。专项问题另算，不与这 15 个位置合并。

| 检索方案 | iTransformer | DKD | SimVP | TDGNN-w | 合计 / 20 |
| --- | ---: | ---: | ---: | ---: | ---: |
| A 关键词 | 1 | 1 | 4 | 1 | 7 |
| B 前 12 段重排 | 1 | 0 | 2 | 1 | 4 |
| C 全文重排 | 1 | 0 | 2 | 1 | 4 |
| D 学习排序 | 0 | 1 | 4 | 1 | 6 |
| E 关键词与全文名次融合 | 1 | 0 | 2 | 1 | 4 |
| F 融合后跨题去重 | 1 | 0 | 2 | 1 | 4 |
| G 学习后跨题去重 | 0 | 2 | 4 | 1 | 7 |

D 没有命中 iTransformer 的存档短语。TDGNN-w 的专项问题里，对应短语从关键词第 1 名变为学习排序第 7 名。对这类论文，工作台同时展示多种候选及原文上下文，仍要回到 PDF 核对。不能按排序分数直接判定复现正确或批准训练。

[迁移方案](COURSE_PLAN.md) · [全部位置及命中](course.json) · [候选复核](course_check.py)

**后续对照。** [按章节查找](SECTION_RESULTS.md)对部分课程论文有用，但普通问题的命中由 587/888 降至 513/888。工作台保留全文方式，另提供分章关键词、分章学习排序与等距浏览。

## 资料边界

按[预先登记的划分](PROTOCOL.md)，888 篇训练论文中用 623 篇拟合、82 篇选型、183 篇作内部确认。[选型](selection.json)后先提交[初始权重](selected.json)，确认后再用全体 888 篇中的 2,098 道可定位问题[重新拟合](refit.json)。训练集中有一篇[缺失正文](EMPTY.md)，题目保留，不构造标签。数据切分以论文为单位。

内部确认的 505 题里，56 题无答案、44 题未定位，剩下的 405 题中另有 34 题缺少完整证据集合。公开开发集 281 篇、1,005 题，分别排除 60、57、88 题。开发集及课程材料已有历史结果，程序未用这些结果拟合模型。这里没有报告未见论文上的完整复现成功率。

## 如何在自己电脑上运行

在仓库根目录执行。仅复算四项汇总时只需 Python 标准库，无需模型文件、数据集或 GPU。

```powershell
python -B -X utf8 -m evidence.accuracy.verify --group reader
```

想直接读取 PDF 时，按[检索环境与材料](../../paper_search/README.md)配置 MiniLM 文件和任务卡，另用项目 CPU 版 PyTorch。`--diverse` 会尽量把重复位置分给其他候选。输出路径须为新文件。示例在本机 DKD 上检查了 455 对文本，15 个位置与 G 的记录逐一相同。

```powershell
python -B -X utf8 paper_search.py --card examples/reproducebench/dkd/task.json --model-dir ../p2a-minilm --ranker evidence/accuracy/retrieval/final.json --diverse --out ../my-dkd-evidence.json
```

若要从原始语料重新训练，使用[原始 QASPER 训练与开发压缩包](../../paper_search/README.md)和上文的 CPU 依赖。在新的输出目录中顺序执行。`cache` 是最长的一步，重跑会核对已保存的分数并继续。内部确认和公开开发必须分开，单独复现时也应在每次评估之前保存训练摘要及权重指纹。

```powershell
$archive = '../qasper-train-dev-v0.3.tgz'
$models = '../p2a-minilm'
$cache = '../study/paragraphs'
$out = '../study/rank'
$common = @('--archive',$archive,'--cache',$cache,'--out',$out)
python -m evidence.accuracy.retrieval.label_check --archive $archive
python -m evidence.accuracy.retrieval.cache --archive $archive --model-dir $models --out $cache
python -m evidence.accuracy.retrieval.train @common --stage choose
python -m evidence.accuracy.retrieval.ablation @common --stage fit-confirm
python -m evidence.accuracy.retrieval.evaluate @common --stage confirm
python -m evidence.accuracy.retrieval.ablation @common --stage score-confirm
python -m evidence.accuracy.retrieval.train @common --stage refit
python -m evidence.accuracy.retrieval.ablation @common --stage fit-dev
python -m evidence.accuracy.retrieval.evaluate @common --stage dev
python -m evidence.accuracy.retrieval.ablation @common --stage score-dev
python -m evidence.accuracy.retrieval.course --cache ../study/course --model-dir $models
python -m evidence.accuracy.retrieval.course --cache ../study/course --frozen $out --out $out
python -m evidence.accuracy.retrieval.course_check --root $out
```
