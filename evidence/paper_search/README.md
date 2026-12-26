# 哪段原文足以支持一项复现要求？

**建议将注意力模型用在查找证据和复核草稿时。** 保留首次全文阅读和附录。只给模型看少量高分段落，会遗漏实现所需的具体约束。在四个已知案例里，DKD 的目标段落从第 2 降至第 4，刚好掉出默认显示范围。选段得分不会改变训练权限。

[课程接入与演示](COURSE.md) · [事前方案](PROTOCOL.md) · [四个问题的排名](cases.json) · [公共开发集计分](summary.json) · [逐题匿名段落编号](qdev.jsonl)

## 先理解两个不同的注意力

读论文时，[检索工具](../../paper_search.py)先用 BM25 找到与英文问题有词汇关联的 12 段，再由 [MiniLM 交叉编码器](https://huggingface.co/cross-encoder/ms-marco-MiniLM-L6-v2/tree/233902d25c440f23af6f7d6e94d2946bac0bee0a)把问题和每一段放进同一序列。在多层自注意力中，问题与正文的词元能彼此交换信息。排序依据是分类头输出的相关性分数。这个检索模型与受测论文自己的网络、训练数据和参数彼此独立。[BERT 段落重排](https://arxiv.org/abs/1901.04085)给出了这类方法的背景。

验证 iTransformer 时，检查的是另一件事。模型把每个变量的历史变成一个词元，自注意力应在变量之间计算。要判断生成代码是否遵循这个定义，需要回到[论文第 5 页](https://arxiv.org/pdf/2310.06625v4#page=5)，核对输入轴、内部计算和数值误差。[历史故障和修复记录](../course_bridge/README.md)可独立复核。

模型内部的某个高权重只能作为观察线索。它不能直接充当原文依据、因果解释、正确概率或代码对齐分。相关争论见 [Jain 与 Wallace](https://arxiv.org/abs/1902.10186) 和 [Wiegreffe 与 Pinter](https://arxiv.org/abs/1908.04626)。

## 面对明确问题时，重排在公开开发集上有帮助

按[对照方案](PROTOCOL.md)处理 [QASPER](https://arxiv.org/abs/2105.03011) v0.3 开发集 281 篇自然语言处理论文的全部 1,005 个问题。每题在它所属的单篇论文正文中查找段落。问题和证据由数据集标注者提供。只在两种排序固定以后，评估程序才读取证据标签。

| 前三段验收条件 | 可计分问题 | BM25 | BM25 后用 MiniLM 重排 | 新命中 / 丢失 | 按题差值 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 命中任意一条标注正文证据 | 888 | 442（49.77%） | 518（58.33%） | 123 / 47 | +8.56 个百分点 |
| 覆盖至少一位标注者的完整证据集 | 800 | 298（37.25%） | 370（46.25%） | 102 / 30 | +9.00 个百分点 |

- 60 题没有可回答的标注，另 57 题找不到能与正文整段匹配的证据。它们均完成排序，未用于计算第一行命中率。再排除没有任一套完整正文标注的 88 题，得到第二行分母。未检验模型判断“无答案”的能力。
- 第一行若改为每篇论文等权平均，276 篇可计分论文的差值为 +7.94 个百分点。按论文成组重采样 2,000 次的描述性 95% 区间为 +4.91 至 +10.97 个百分点。同一论文内的问题相互关联。
- 原始 12 段候选只在 710/888 题中包含至少一条标注。其余 178 题，仅重排候选无法找到指定原文。若材料不足，应扩大查找范围并检查原 PDF、表格、附录，必要时请求确认。
- 使用 CPU 测试 12,031 个问题与段落组合，58 个触及 512 词元截断。按原段落 ID 计分，命中不保证答案位于截断后仍可见的部分。脚本记录的循环耗时约 339 秒，未含模型下载或安装。
- 本实验测量段落定位，未要求回答问题或重新训练任何模型。QASPER 的正文结构和问题分布与课程测评集有别。这里的命中率没有纳入 ReproduceBench 成绩，也没有用来估算 API 费用。

## 对作业中特定段落的检查

四个问题是根据已公开的机制编写的，事先知道要核对的页和短语。每次按页切为 130 词的片段，步长 96，只给排序器问题和正文。下表统计**指定短语**所在段落的最高名次，其他段落也可能支持同一要求。

| 已知问题 | 目标 PDF 页 | 关键词名次 → 重排名次 | 只看重排前三段 |
| --- | ---: | ---: | --- |
| iTransformer 计算哪些词元的相关性 | 5 | 9 → 7 | 没看到指定的公式说明 |
| DKD 怎样将两种损失分别加权 | 5 | 2 → 4 | 看到概述，漏了这段具体说明 |
| SimVP 的 Inception 模块如何组织 | 4 | 2 → 1 | 命中 |
| TDGNN-w 怎样聚合各层表示 | 5 | 1 → 1 | 命中 |

**补充探索**。进一步只用任务卡里的方法名与数据集名填充五个通用问题，每问取三段。排名完成后，回查四篇论文首轮存档的 20 个原文短语。详见[逐条记录](coverage.json)。这些片段预先存在，不能当作完备的机制清单，也没有代表所有正确写法。

| 论文 | BM25 覆盖 | 重排覆盖 | 已知短语按页全文核对 |
| --- | ---: | ---: | ---: |
| iTransformer | 1/5 | 1/5 | 5/5 |
| DKD | 1/5 | 0/5 | 5/5 |
| SimVP | 4/5 | 2/5 | 5/5 |
| TDGNN-w | 1/5 | 1/5 | 5/5 |

全文核对需要已生成的引文，只能确认这些短语确实存在。7/20 和 4/20 衡量本次给出的候选是否包含历史引文，不能解读为理解正确率。通用大问题与面向具体信息的问题效果不同。基于这些结果，当前全文分析入口保持原样。

## 怎样运行

在仓库根目录执行。只复算公共集排名，使用标准库即可。

```powershell
python -B -X utf8 -m evidence.paper_search.score
python -B -X utf8 -m unittest discover -s tests -p test_paper_search.py -q
```

快速演示只需要项目的 pypdf 和仓库已带的 iTransformer PDF。下面的 `--review` 用于检查以前的分析结果。新任务可以省略，默认由任务卡构造五个通用问题。多次指定 `--question` 可以改用明确的英文问题。

```powershell
python -X utf8 paper_search.py --card examples/reproducebench/forecast/task.json --question "In iTransformer, how does self-attention compute correlations and which tokens interact?" --review evidence/auto_verification/itransformer/extract/mechanisms.json --out ../reading-lexical.json
```

如需重排，在独立 Python 3.12 环境中准备下面的可选依赖及约 24 MB 的固定模型文件。预检会校验两个文件的 SHA-256。脚本只使用 CPU 推理，缺文件时明确报错。

```powershell
python -m pip install numpy==2.1.2 pypdf==5.9.0 tokenizers==0.21.4 onnxruntime==1.22.1
$dir = '../p2a-minilm'
New-Item -ItemType Directory -Path $dir
$base = 'https://huggingface.co/cross-encoder/ms-marco-MiniLM-L6-v2/resolve/233902d25c440f23af6f7d6e94d2946bac0bee0a'
curl.exe -fL "$base/tokenizer.json" -o "$dir/tokenizer.json"
curl.exe -fL "$base/onnx/model_quint8_avx2.onnx" -o "$dir/model_quint8_avx2.onnx"
python -X utf8 paper_search.py --card examples/reproducebench/forecast/task.json --model-dir $dir --review evidence/auto_verification/itransformer/extract/mechanisms.json --out ../reading-review.json
```

输出 JSON 含问题、页码、页内起始词偏移、段落、关键词名次和最终名次。段落来自本地 PDF，请将完整输出保留在本地。用户需回到原 PDF 确认公式、图表和上下文。若额外传入 [全文分析](../../paper_analysis.py)生成的 `draft.json` 或 `mechanisms.json`，控制程序在检索结束后另做引文核对。

- `in_shortlist` 表示指定页的短语出现在所展示片段中。`full_text_only` 表示只有回查该页正文才能定位。
- `check_page` 表示引文出现在别页。`missing` 表示无法定位。若多页出现同一个短语，报告给出全部匹配页。
- 每条均保留 `semantic_review_required`，状态为 `needs_review`，并且 `training_authorized=false`。文字出现不能自动证明规格或实现正确。排序器不调用云端模型。

## 重跑对照

在上面的环境中使用新文件名。公共集压缩包包含训练集和开发集，脚本校验摘要后仅读取开发集 JSON，不展开文件。重放项目案例另需按四张任务卡准备相同版本的本地论文，无需训练数据。

```powershell
curl.exe -fL "https://qasper-dataset.s3.us-west-2.amazonaws.com/qasper-train-dev-v0.3.tgz" -o ../qasper-train-dev-v0.3.tgz
python -B -m evidence.paper_search.qasper --archive ../qasper-train-dev-v0.3.tgz --model-dir $dir --out ../qdev-repeat.jsonl
python -B -m evidence.paper_search.score --receipt ../qdev-repeat.jsonl --write ../qdev-summary.json
python -B -m evidence.paper_search.cases --model-dir $dir --out ../cases-repeat.json
python -B -m evidence.paper_search.coverage --model-dir $dir --out ../coverage-repeat.json
```

可与 [summary.json](summary.json)、[cases.json](cases.json)、[coverage.json](coverage.json) 对照。不同处理器上的量化计算可能导致临界段落顺序变化。重新计分时应同时保留本机版本和全部记录。
