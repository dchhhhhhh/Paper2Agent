# Paper2Agent 本地复现工作流

任务以一个独立目录保存。默认位置为仓库内已忽略的 `.paperflow/`。一份任务只对应一篇论文、一个实验配置和一条运行记录。GitHub 只发布审核后的代码与轻量记录。原始提示、模型响应、数据、权重和预测数组留在本机。

## 核对材料与规格

请在仓库根目录执行。先按[项目说明](../README.md)准备对应材料。Python 3.12 和 [requirements.txt](../requirements.txt) 是 CPU 环境基础。按选定论文核对 PDF、任务卡、接口、加载器或教师权重、数据集、配置和独立验证程序。已有项目材料以 [releases.json](releases.json) 为准。论文可用 `--paper 路径` 指定同版本的文件。

```powershell
python -m paperflow new itransformer --name traffic-study
python -m paperflow new dkd --name dkd-study
python -m paperflow status traffic-study
python -m paperflow prepare traffic-study
```

- 默认 `reviewed` 会重读全文，将已有模型提取的五条机制逐项定位。每条有稳定标识、PDF 页码、原文短语、可核验主张、反例和对应独立检查名称。页码匹配仅说明短语存在。
- `--mode live` 使用已登录的 Codex CLI，按已发布验证器的五个主题，从论文全文重新提取，再由另一个无工具上下文复审。模型只能看到论文、实验与接口，复审时另有本次提取草稿。独立检查名称、验证器代码、参考成绩、数据、教师权重均不提供给模型。CPU 选择由程序另存。复审出现未决冲突时停止。
- 例子 `python -m paperflow new dkd --mode live --name dkd-read`。证明复审中断可恢复时，可在草稿存盘后终止进程，再执行 `python -m paperflow prepare dkd-read`。已有草稿会按指纹复用。首轮缺数据停在输入阶段，补齐后也用同一条恢复命令。
- 任务目录内 `task.json`、`artifacts/inputs.json`、`artifacts/spec.json` 依次保存状态和事件、材料指纹、论文要求与本机设置。训练与测试只能使用通过后续检查的单一源码版本。两篇论文分别只支持宽度 32 的 Traffic-96 和单轮 DKD，完整论文规模需另行审核。
