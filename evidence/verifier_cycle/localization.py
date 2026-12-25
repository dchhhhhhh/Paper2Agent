"""Link each explanatory judgment to a passing and failing measurement, without changing scores."""
from collections import Counter
from .produce import HERE, BLIND, read_json, save
from .report import NAMES, TITLES, record_link, summarize
from .assess import rows

NAMES_GRADE={"direct":"直接定位","indirect":"间接区分","unsupported":"依据不符","miss":"未检出"}


def get_check(item,name,expected):
    c=[v for v in item["checks"] if v["check"]==name]
    if len(c)!=1 or c[0]["status"]!=expected:
        raise ValueError((name,expected))
    return c[0]["detail"]


def links(summary,notes,observations=rows):
    result={}
    used=set()
    for task,r in summary.items():
        result[task]={}
        for stage in BLIND:
            group=r["panels"][stage]
            base=next(iter(group["cases"]))
            for role in ("reference","candidate"):
                arm=r[role]
                stat=group["results"][arm]
                data=observations(task,stage,arm)
                for k,choices in stat["paired"].items():
                    key="/".join((task,stage,k,arm))
                    if choices:
                        item=notes[key]
                        used.add(key)
                        rating,name,rationale=item
                        if not (rating in NAMES_GRADE and rating!="miss" and name in choices and rationale.strip()):
                            raise ValueError(("Invalid evidence",key))
                        evidence=dict(check=name,control=get_check(data[base],name,"passed"),
                                      changed=get_check(data[k],name,"failed"),explanation=rationale)
                    else:
                        rating="miss"
                        evidence={}
                    result[task][key]=dict(role=role,arm=arm,panel=stage,case=k,
                        parent_status=stat["status"][base],status=stat["status"][k],
                        classification=rating,paired_checks=choices,**evidence)
    if set(notes)!=used:
        raise ValueError(("Extraneous annotation",set(notes)-used))
    return result


def clean(text):
    return text.replace("|","／").replace("\n"," ")


def render(summary,details):
    lines=["# 检出了差异，能说清楚原因吗","",
        "仅解释两次入选程序对新留出错例的判断。先按同名配对筛选，再结合实现变动和测量分级。"
        "这一步由报告撰写者阅读记录完成，未用于打分、选优或修订。"
        "分级说明见 [SECONDARY.md](SECONDARY.md)，逐条测量摘自 [localization.json](localization.json)。","",
        "| 任务 | 版本 | 直接定位 | 间接区分 | 依据不符 | 未检出 |","| --- | --- | ---: | ---: | ---: | ---: |"]
    for task,items in details.items():
        for name,role in (("上次入选","reference"),("本次冻结","candidate")):
            counts=Counter(z["classification"] for z in items.values() if z["role"]==role)
            lines.append(f"| {NAMES[task]} | {name} | "+" | ".join(str(counts[k]) for k in NAMES_GRADE)+" |")
    translate=dict(passed="放行",failed="拒绝",inconclusive="待核")
    for task,items in details.items():
        for panel in BLIND:
            lines.extend(["",f"## {NAMES[task]} · {TITLES[panel]}","",
                "| 错例 | 程序 | 母版 / 变体 | 分级 | 选取的检查及理由 |",
                "| --- | --- | --- | --- | --- |"])
            for k,meta in summary[task]["panels"][panel]["cases"].items():
                if meta["label"]!="incorrect":
                    continue
                for role in ("reference","candidate"):
                    arm=summary[task][role]
                    item=items[f"{task}/{panel}/{k}/{arm}"]
                    desc=(f"`{item['check']}` "+item["explanation"] if item["paired_checks"]
                        else "没有在母版通过、又在变体失败的同一项检查。")
                    status=translate[item["parent_status"]]+" / "+translate[item["status"]]
                    row=[k,f"[{arm}]({record_link(task,panel,arm)})",status,
                         NAMES_GRADE[item["classification"]],clean(desc)]
                    lines.append("| "+" | ".join(row)+" |")
                lines.append("| 变动 |  |  |  | "+clean(meta["description"])+" |")
    return "\n".join(lines)+"\n"


def build(summary):
    details=links(summary,read_json(HERE/"local_notes.json"))
    return details,render(summary,details)


if __name__=="__main__":
    details,text=build(summarize())
    save(HERE/"localization.json",details)
    with (HERE/"LOCALIZATION.md").open("x",encoding="utf8",newline="\n") as f:
        f.write(text)
