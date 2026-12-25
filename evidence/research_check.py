"""Check the complete research bundle and regenerate its high-level tables offline."""
import argparse
from collections import Counter
from pathlib import Path

from .verifier_cycle import localization, produce
from .retained_checks import audit as latest, matrix
from .matched_controls import audit as matched, matrix as listing, compatibility, conditions, support
from .matched_controls import confirmation, sensitivity
from .decision_trace import summary as diagnostic
from .automatic_feedback import run as contrast
from .auto_observation import report as observer, expand
from verification_planner import read_json

HERE=Path(__file__).resolve().parent


def check_replays():
    result=read_json(produce.HERE/"repetition.json")
    by_task=Counter()
    for file in (produce.HERE/"run").glob("*/*/*.json"):
        data=read_json(file)
        by_task[data["task"]]+=len(data["rows"])
    if not result["all_programs"] or result["observations"]!=sum(by_task.values()):
        raise ValueError("Missing measurements")
    if any(v["observations"]!=by_task[task] or v["witness_panels"]!=len(produce.PANELS)
           for task,v in result["by_task"].items()) or set(by_task)!=set(result["by_task"]):
        raise ValueError("Repeated panel counts disagree")
    trace_repeat=read_json(HERE/"observation_repair"/"repetition.json")
    if trace_repeat["rows"]!=sum(len(read_json(p)["rows"]) for p in
                                (HERE/"observation_repair"/"run"/"fresh").glob("*.json")):
        raise ValueError("Repair replay count")
    return result,trace_repeat


def traces():
    result=observer.summarize(observer.ARCHIVE)
    if result!=read_json(observer.HERE/"summary.json"):
        raise ValueError("Unexpected diagnostic results")
    extra=read_json(observer.HERE/"expanded.json")
    if extra["limits"]!=expand.LIMITS:
        raise ValueError("Different retry limits")
    previous={name+"/"+key:expand.compact(rows[key]["trace"])
              for _,name,key,_,rows in expand.plans(observer.ARCHIVE)}
    if previous != {name:x["prior"] for name,x in extra["trials"].items()}:
        raise ValueError("Missing or extra capped replays")
    return result,extra


def table(header,rows):
    def row(fields):
        return "| "+" | ".join(str(x) for x in fields)+" |"
    return [row(header),row(["---"]*len(header)),*(row(r) for r in rows),""]


def matched_section():
    frozen=read_json(matched.HERE/"sealed.json")["selection"]
    fresh=read_json(matched.HERE/"summary.json")
    doc=["## 最后一轮用相近的正确改写作第二个对照","",
         "普通检出只和母版比。双对照要求同一个检查在母版与对应正确改写上均通过、在单错改写上失败。"
         "严格计分还要求两个正确版本的所有检查完整通过。对照与母版重合时只有一份正确参照。"
         "三项分数都需要和故障定位分开解读。",""]
    dev=[]
    final=[]
    checks=[]
    for task,choice in frozen.items():
        display=listing.DISPLAY[task]
        for key,study in choice["development"]["tests"].items():
            dev.append([display,key,*listing.counts(study)])
        for key,study in fresh[task]["trials"].items():
            final.append([display,key,*listing.counts(study)])
        history=choice["history"]
        full=sum(len(r["status"]) for r in history.values())
        ret=sum(r["original_links"] for r in history.values())
        lost=sum(len(c) for r in history.values() for c in r["lost"].values())
        repeat=fresh[task]["confirmation"]
        checks.append([display,choice["development"]["first"],full,f"{ret-lost}/{ret}",
                       choice["candidate"],"通过" if choice["qualified"] else "待核",
                       sum(v["rows"] for v in repeat.values()),
                       sum(len(v["changed_details"]) for v in repeat.values())])
    doc+=["### 已经看过的七例用于排序","",
          "本轮 old 在 SimVP 中对应 p1，在 TDGNN-w 中仍对应 r3。相同实现上的重复测量不扩充样本量。",""]
    doc+=table(["任务",*listing.HEADER],dev)
    doc+=table(["任务","第一名","其他历史例数","旧配对项保留","冻结程序","开发验收","新例复测","记录变化"],checks)
    doc+=["### 冻结后换一组新样本",""]
    doc+=table(["任务",*listing.HEADER],final)
    compatibility_test=compatibility.check()
    evidence=support.verify()
    reviews=[]
    for task,choice in frozen.items():
        for key in fresh[task]["trials"]:
            group=[x for name,x in evidence.items() if name.startswith(f"{task}/{key}/")]
            scores=Counter(x["grade"] for x in group)
            unique=[x["evidence"] for x in group if x["evidence"]["control"]!="base"]
            reviews.append([listing.DISPLAY[task],key,
                f'{sum(r["hit"] for r in unique)}/{len(unique)}',*[scores[k] for k in support.QUALITY]])
    doc+=table(["任务","程序","有相近改写的严格检出","直接证据","间接证据","证据不足"],reviews)
    extra=conditions.check()
    witnesses=[]
    for t,data in extra.items():
        rows=data["cases"]
        pos=max(x["max_ratio"] for x in rows.values() if x["label"]=="correct")
        neg=min(x["min_ratio"] for x in rows.values() if x["label"]=="incorrect")
        witnesses.append([listing.DISPLAY[t],len(data["seeds"]),f"{pos:.3g}",f"{neg:.3g}",
                          sum(r["departures"] for r in rows.values())])
    doc+=["另用生成样本自带的数值自检比较前向与梯度。只核对[样本标注是否稳定](matched_controls/PANELS.md)，"
          "不将种子数加入验证程序的样本总数。",""]
    doc+=table(["任务","追加种子","正确最大相对差","错误最小相对差","超出资格规则的次数"],witnesses)
    doc+=[f'对采用本地记录复制的旧程序补做 {sum(v["rows"] for v in compatibility_test.values())} 条兼容性复查。'
          f'与旧程序原始记录有差异的共 {sum(len(v["changed_details"]) for v in compatibility_test.values())} 条。'
          "直接与间接是报告撰写者对原始观测的分级。","",
          "[为什么需要第二个正确版本](retained_checks/README.md) · [本轮逐例核对](matched_controls/MATRIX.md) · "
          "[逐项证据分级](matched_controls/EVIDENCE.md) · "
          "[具体判断和适用范围](matched_controls/README.md)",""]
    return doc


def build():
    matched.verify()  # Includes previous decisions and generated patches.
    if listing.render()!=(matched.HERE/"MATRIX.md").read_text(encoding="utf8"):
        raise ValueError("Matched comparisons changed")
    contrast.verify()  # Includes the reference, automatic-question and prior trace studies.
    if matrix.render()!=(latest.HERE/"MATRIX.md").read_text(encoding="utf8"):
        raise ValueError("Detailed table changed")
    data=read_json(produce.HERE/"summary.json")
    detail,notes=localization.build(data)
    if (detail!=read_json(produce.HERE/"localization.json")
            or notes!=(produce.HERE/"LOCALIZATION.md").read_text(encoding="utf8")):
        raise ValueError("Evidence classification changed")
    repeated,control=check_replays()
    traced,expanded=traces()
    if sensitivity.render()!=(matched.HERE/"SENSITIVITY.md").read_text(encoding="utf8"):
        raise ValueError("Grouped sensitivity changed")
    final=confirmation.verify()
    extra=diagnostic.verify()["measurements"]
    seen=sum(g["coverage"]["events"] for g in extra.values())
    runs=sum(g["coverage"]["total"] for g in extra.values())
    altered=sum(g["coverage"]["changes"] for g in extra.values())
    suffixes=Counter()
    for g in extra.values():
        suffixes.update(g.get("backlinks",{}))
    candidates=read_json(latest.HERE/"sealed.json")["selection"]
    test=read_json(latest.HERE/"summary.json")
    arms=read_json(contrast.HERE/"summary.json")["totals"]
    display={"simvp":"SimVP","tdgnn":"TDGNN-w"}
    doc=["# 一种能运行的错误实现，Agent 能发现吗","",
         "最值得追问的是，程序拒绝错误代码的理由，会不会也把写法相近的正确代码挡住。"
         "一个例子是把四个小卷积合在一起算。正确版本和错误版本都调用一次大卷积，区别在于下一层实际收到了哪些通道。"
         "可以先看[四个例子的数学和实测数据](matched_controls/DEVELOPMENT.md)，再看[最后一轮的新题结果](matched_controls/README.md)。","",
         "这里记录三轮先冻结、再评测的结果，以及针对一个误判的修订对照。每项实验的程序、样本和分母不同。"
         "第一轮的新样本进入下一轮回归后，就不再算新样本。所有数字均来自已运行的小模型验证程序，未训练视频或图预测器。","",
         "## 哪些步骤可以跨任务复用","",
         "```mermaid","flowchart LR",
         '    P["论文与公开任务接口"] --> A["生成验证程序"]',
         '    P --> B["独立生成等价与单错样本"]',
         '    B --> Q["独立复核与三组种子自检"]',
         '    Q --> D["已公开样本的对照运行"]',
         '    A --> D',
         '    D --> F["依据匿名证据修订"]',
         '    F --> H["复查旧证据并冻结"]',
         '    P --> G["另留新实现并公开指纹"]',
         '    G --> N["冻结后审核新组并自检"]',
         '    H --> N',
         '    N --> E["在新组上评价"]',
         "```","",
         "验证程序由模型按论文分别生成。任务边界、调用接口和评分规则由项目规定。"
         "对已公开历史样本，最近的正确对照由阅读代码后指定。新组在生成前规定继承关系，审核者另行核对。"
         "两篇论文都已用于开发，当前测的是适应新写法的能力。","",
         "## 第一轮用两组新实现检验观测位置与多条件干预",""]
    main=[]
    for task,summary in data.items():
        for group in ("previous_choice","choice"):
            counts=Counter()
            for panel in produce.BLIND:
                r=summary["panels"][panel]["totals"][group]
                counts.update({k:v for k,v in r.items() if type(v) is int})
            arm=summary["reference" if group=="previous_choice" else "candidate"]
            main.append([display[task],arm,f'{counts["accepted"]}/{counts["correct"]}',
                         counts["false_reject"],counts["unclear_correct"],
                         f'{counts["hits"]}/{counts["faulty"]}',counts["false_accept"]])
    doc+=table(["任务","程序","正确通过","正确误拒","正确待核","错例配对检出","错误放行"],main)
    labels=Counter(x["classification"] for group in detail.values() for x in group.values()
                   if x["role"]=="candidate")
    doc+=[f'入选程序在 {sum(labels.values())} 次配对中有 {labels["direct"]} 次直接支持目标性质。'
          "这是阅读原始证据后的分级。看到运行差异，还需要确认测到的是否恰好是错误的原因。","",
          "[初稿稳定性及选择过程](verifier_cycle/README.md) · [跳连与样本独立性](verifier_cycle/INTERVENTIONS.md) · "
          "[逐条定位依据](verifier_cycle/LOCALIZATION.md)","",
          "## 再修订时要求每个旧配对项都保留",""]
    development=[]
    fresh=[]
    for task,choice in candidates.items():
        for key,trial in choice["history"].items():
            c=trial["counts"]
            selected="采用" if choice["candidate"]==key else ""
            development.append([display[task],key,f'{c["accepted"]}/{c["correct"]}',
                f'{c["hits"]}/{c["incorrect"]}',f'{c["links"]-c["lost"]}/{c["links"]}',
                c["missing"],selected])
        for key,trial in test[task]["trials"].items():
            c=trial["counts"]
            fresh.append([display[task],key,f'{c["accepted"]}/{c["correct"]}',c["false_reject"],c["hold"],
                  f'{c["hits"]}/{c["incorrect"]}',c["released"],c["error_hold"]])
    doc+=table(["历史任务","程序","正确通过","错例配对检出","旧配对项保留","缺少检查","决策"],development)
    doc+=["old 表示各自的上轮入选程序。同一错误可以由多项检查发现。旧配对项要求同一个检查仍能区分同一个母版与错例。","",
          "### 提前生成、冻结后打开的实现单列评估",""]
    doc+=table(["另留任务","程序","正确通过","误拒","正确待核","配对检出","错误放行","错误待核"],fresh)
    doc+=["[候选准入条件](retained_checks/PROTOCOL.md) · [逐例配对和新进程复查](retained_checks/MATRIX.md)",""]
    doc+=matched_section()
    doc+=["## 对同一次已知误拒，哪种反馈有助于保留检出","",
          "这里只考察 d3 的三项前向问题。A、B 组各修订三次。C 组使用自动跟踪选点，在原控制组公开后追加三次。"
          "这几组都反复使用相同三个目标错例，单独列示。",""]
    comparisons=[]
    for key,name in (("A","仅检查结果"),("B","人工指定观测位置"),("C","自动选择观测位置")):
        x=arms[key]
        n=x["n"]
        links=arms["original"]["old_paired"]*n
        targets=len(contrast.earlier.FOCUS)*n
        comparisons.append([name,f'{x["repaired"]}/{n}',f'{links-x["lost"]}/{links}',
                            f'{x["hits"]}/{targets}',x["target_hold"],x["new_releases"],f'{x["regression_pass"]}/{n}'])
    doc+=table(["反馈","修好误拒","保留原检出","目标配对检出","目标待核","新增历史误放","综合达标"],comparisons)
    doc+=["[原实验与控制样本](observation_repair/README.md) · [自动观测的覆盖范围](auto_observation/README.md) · "
          "[自动反馈方案](automatic_feedback/PROTOCOL.md) · [原始统计](automatic_feedback/summary.json)","",
          "自动选点的三份修订虽然都修好了这个误拒，但各自仍放行 9/15 个历史错误。"
          "“新增历史误放”只数原程序未放行、本次才放行的错误。"
          "三项前向检查的覆盖范围见[自动反馈报告](automatic_feedback/README.md)。","",
          "## 一种改写同时改变了两项分数","",
          "去掉从同一份融合改写派生的两个错例，SimVP 新旧程序在剩余两例上均为普通 2/2、双对照 2/2、严格 1/2。"
          "双对照增加的一例来自对求和轴的区分，普通检出少的一例与加减号有关。"
          "[按对照分组的敏感性分析](matched_controls/SENSITIVITY.md)是事后分析，只用标准库从原始记录复算。","",
          "## 验证程序已经量到了负号，为什么还会放过这项检查","",
          "融合后的四路响应中，第四路 1,920 个位置的单位响应从 +1 变成 −1。程序用实测增益除掉了标记中的符号，"
          "仍能正确还原坐标。坐标验证通过，符号没有单独核查。错误版本最后在其他检查上待核。","",
          f'冻结后另对 {runs} 条运行记录做[事后追踪](decision_trace/README.md)，得到 {seen} 次状态返回，'
          f'完整结果改变 {altered} 条。对没有这种返回形式的程序，另从 {suffixes["reported"]} 条报告说明中找回 '
          f'{suffixes["linked"]} 条的候选测量，{suffixes["ambiguous"]} 条有多种候选。'
          "这些观察用于解释，未增加检出计数。","",
          "## 复查记录","",
          f'- 双对照[完整重放](matched_controls/repetition.json)共 {final["observations"]} 条，'
          f'{final["identical_files"]}/{final["files"]} 份文件逐字节一致，'
          f'状态变化 {final["changed_status"]} 条，明细变化 {final["changed_details"]} 条。'
          "[组员复跑方法](matched_controls/REPLAY.md)",
          f'- 主实验重放 {repeated["observations"]} 次，判定差异 {len(repeated["differences"])} 次，'
          f'明细差异 {len(repeated["detail_differences"])} 次，样本数值自检差异 {len(repeated["witness_differences"])} 组。',
          f'- 跟踪反馈实验重放 {control["rows"]} 次，原始记录差异 {len(control["changed_details"])} 次。',
          f'- 自动跟踪 {traced["total"]["rows"]} 次，返回结果变化 {traced["changed"]} 次。'
          f'对记录受限的 {len(expanded["trials"])} 次追加复跑。',
          "","在仓库根目录运行 `python -B -X utf8 -m evidence.research_check` 可核对归档、重新判分并检查本页表格。"
          "此命令只读取已有记录。模型重新生成与逐例执行应按各实验的说明分别操作。",""]
    return "\n".join(doc)


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--write",action="store_true")
    dest=HERE/"RESULTS.md"
    args=cli.parse_args()
    output=build()
    if args.write:
        with dest.open("x",encoding="utf8",newline="\n") as f:
            f.write(output)
    if output!=dest.read_text(encoding="utf8"):
        raise ValueError("Research summary differs from reconstructed results")
    print("归档、选择规则、逐例证据和研究汇总均已核对。")
