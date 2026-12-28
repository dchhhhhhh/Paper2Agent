# 章节只是线索，怎样知道它有没有用

**继续保留原来的全文学习排序。** 针对不同问题学习章节权重，在公开开发集多找齐了 7 套证据，但同时少了 2 道至少命中一处的题目。训练集内独立确认的两项均下降，四篇课程论文的短语覆盖也下降。未达到[预定采用条件](BIAS.md)。

[预先登记](https://github.com/dchhhhhhh/Paper2Agent/commit/a7779f7) · [第一次冻结](https://github.com/dchhhhhhh/Paper2Agent/commit/9830fd3) · [第二次冻结](https://github.com/dchhhhhhh/Paper2Agent/commit/b3f256a) · [逐题检查](bias_check.py)

## 只加九个参数，哪些题会换位置

原有模型 D 给每个段落打分。H 根据问题类型把相应章节全部提前。G 从训练数据估计方法、实验和其他章节的三个固定偏移。E 再细分提问类型，一共九个偏移。两次分别从 1,514 和 2,098 道有证据的问题学习。后一组的实验类问题对三个章节的调整分别约为 −0.329、+0.703 和 −0.374。即使参数容易解释，仍需核对每次改动影响的题。

| 前三段证据 | 全文 D | 整章提前 H | 统一偏移 G | 按题型偏移 E | E 相对 D 新增 / 丢失 | 变化与区间，百分点 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 内部确认，任一 / 405 | 243 | 215 | 247 | 242 | 13 / 14 | −0.25 [−2.85, 2.34] |
| 内部确认，完整 / 371 | 185 | 154 | 188 | 183 | 9 / 11 | −0.54 [−3.10, 1.90] |
| 公开开发，任一 / 888 | 587 | 513 | 585 | 585 | 29 / 31 | −0.23 [−1.94, 1.44] |
| 公开开发，完整 / 800 | 413 | 355 | 419 | 420 | 29 / 22 | +0.88 [−0.80, 2.55] |

每一行只保留相应指标能评分的题。区间为按论文聚类重采样 2,000 次的中间 95%。所有区间均包含零。两次拟合的训练样本和评估样本在各自轮次内按论文分离。此前已经看过同一批文献的基线表现，此处属于后续比较。不能从命中数推断论文理解准确率。

## 课程论文的原文还能找到吗

保持每篇 5 个通用问题，每问 3 个窗口，跨问题去重。表内 D 是这里的去重基线，对应[旧对照](SECTION_RESULTS.md)的 G。下表 G 代表本轮的三参数模型。与过去保留重复位置的 6/20 分开解读。

| 原文短语 | 全文 D | 整章提前 H | 统一偏移 G | 按题型偏移 E |
| --- | ---: | ---: | ---: | ---: |
| iTransformer / 5 | 0 | 3 | 0 | 0 |
| DKD / 5 | 2 | 1 | 0 | 1 |
| SimVP / 5 | 4 | 3 | 3 | 3 |
| TDGNN-w / 5 | 1 | 1 | 1 | 1 |
| 合计 / 20 | 7 | 8 | 4 | 5 |
| 同四篇的其他非重合窗口 / 5 | 0 | 2 | 0 | 0 |

保留全文排序并提供分章浏览，更方便对照原文。尤其在 iTransformer 上，即使排名没有找到指定短语，也不能据此推定论文中缺少相应方法。

## 复核和重放

从[确认记录](confirm-effect.json)和[开发记录](dev-effect.json)回查，可直接运行 `python -B -X utf8 -S -m evidence.accuracy.retrieval.bias_check`。它用训练汇总校验参数满足优化条件，从每一题分节最高的候选、冻结权重和原标注复算两项指标。这个检查不需要原 PDF、模型或测试图像，无法替代从原文重算候选。

从头运行需先按[原流程](README.md)准备相同 QASPER 语料、论文、模型及课程窗口缓存。冻结的读取程序把课程缓存的校验值读作内层字段。第一次开发集执行在读取课程缓存时中断，未产出开发集计分。增加[独立的兼容转换](bias_input.py)核对卡片、论文、问题和所有分数，在新目录只复制校验字段到对应位置。保留原缓存及已经发布的评分规则和权重，然后重新执行。

```powershell
python -m evidence.accuracy.retrieval.bias_input --cache ../study/course --out ../study/course-for-bias
$out = '../study/soft-sections'
$argsBias = @('--archive',$archive,'--cache',$cache,'--course','../study/course-for-bias','--out',$out)
foreach ($step in 'fit-confirm','test-confirm','fit-dev','test-dev') {
    python -m evidence.accuracy.retrieval.bias_run @argsBias --stage $step
    if ($LASTEXITCODE -ne 0) { throw $step }
}
python -S -m evidence.accuracy.retrieval.bias_check --root $out
```

各评估步骤会先核对本地拟合记录与已发布记录的指纹。环境或排序分数改变时请单独报告，避免覆盖原实验。
