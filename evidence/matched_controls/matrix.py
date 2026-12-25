"""Render positive, negative and matched-positive records from raw measurements."""
import argparse
from functools import lru_cache

from .generate import BASE, TASKS, HERE, DEVELOPMENT, FRESH, prior, origin, read_json
from .experiment import RUN, location, panel
from .results import summarize, missing

LABELS={"passed":"过","failed":"拒","inconclusive":"待"}
DISPLAY={"simvp":"SimVP","tdgnn":"TDGNN-w"}
HEADER=["程序","正确通过","误拒","正确待核","普通检出","双对照","严格","错误放行","错误待核","缺项","异常"]


def table(header,rows):
    def row(fields):
        return "| "+" | ".join(str(x).replace("|","&#124;").replace("\n"," ") for x in fields)+" |"
    return [row(header),row(["---"]*len(header)),*(row(r) for r in rows),""]


def counts(data):
    ordinary=data["ordinary"]
    correct=ordinary["raw"]["correct"]
    faulty=ordinary["raw"]["incorrect"]
    denominator=sum(faulty.values())
    return [f'{correct["passed"]}/{sum(correct.values())}',correct["failed"],correct["inconclusive"],
            f'{ordinary["hits"]}/{denominator}',f'{data["dual_hits"]}/{denominator}',
            f'{data["full_hits"]}/{denominator}',faulty["passed"],faulty["inconclusive"],
            missing(data),ordinary["errors"]]


def path_for(task,stage,key):
    if stage==DEVELOPMENT and key==BASE:
        return prior.location(prior.RUN,task,FRESH,origin(task)[0])
    return location(RUN,task,stage,key)


def rel(p):
    if p.is_relative_to(HERE):
        return p.relative_to(HERE).as_posix()
    return "../"+p.relative_to(HERE.parent).as_posix()


@lru_cache(maxsize=None)
def marks(path):
    lines=path.read_text(encoding="utf8").splitlines()
    return {key:lines.index('    "'+key+'": {')+1 for key in read_json(path)["rows"]}


def cite(p,name,status):
    return f'[{name} {LABELS[status]}]({rel(p)}#L{marks(p)[name]})'


def appendix(task,stage,arms):
    cases=panel(task,stage)[1]
    paths={k:path_for(task,stage,k) for k in arms}
    out=table(HEADER,[[f'[{k}]({rel(paths[k])})',*counts(score)] for k,score in arms.items()])
    cells=[]
    for k,c in cases.items():
        row=[k,c["description"]]
        for name,info in arms.items():
            row.append(cite(paths[name],k,info["ordinary"]["status"][k]))
        cells.append(row)
    out+=table(["编号","实现变化",*arms],cells)
    links=[]
    for name,info in arms.items():
        p=paths[name]
        for fault,d in info["details"].items():
            hits="、".join(d["supported_by_both"]) or "无"
            common="、".join(d["failed_on_correct_too"]) or "无"
            links.append([name,cite(p,fault,d["case_status"]),cite(p,d["control"],d["control_status"]),
                          hits,common,"是" if d["hit"] else "否"])
    return out+table(["程序","单错","正确对照","两者均过而错例失败的项","相近正确实现也失败的项","严格检出"],links)


def render():
    results=summarize()
    if results!=read_json(HERE/"summary.json"):
        raise ValueError("Different fresh outcome")
    plan=read_json(HERE/"sealed.json")["selection"]
    doc=["# 双对照逐例核对","",
         "过表示每一项通过。拒表示至少一项失败。待表示证据不足或执行异常。各编号链接到对应的原始记录。",
         "普通检出要求母版在同一项通过而错例在该项失败。双对照还要求相近的正确版本也通过这一项。"
         "严格计分再要求两份正确程序完整放行。若最近的对照是母版，这两个参照重合。","",
         "[评分协议](PROTOCOL.md) · [冻结选择](sealed.json) · [新组结果](summary.json)",""]
    for task in TASKS:
        decision=plan[task]
        development=decision["development"]
        earlier=decision["previous"]
        lines=decision["history"]
        lost=sum(len(v) for s in lines.values() for v in s["lost"].values())
        total=sum(s["original_links"] for s in lines.values())
        size=sum(len(s["status"]) for s in lines.values())
        chosen=decision["candidate"]
        rank="、".join(development["order"])
        doc+=[f'## {DISPLAY[task]} 的七个开发样本',"",
             f'old 对应上一轮 {earlier}。预先指定的排序得到 {rank}。'
             f'第一名在另外 {size} 条历史记录中保留 {total-lost}/{total} 项旧证据，'
             f'缺少 {sum(missing(s) for s in lines.values())} 项检查。'
             f'冻结程序为 {chosen}。综合开发验收{"通过" if decision["qualified"] else "未通过"}。',""]
        doc+=appendix(task,DEVELOPMENT,development["tests"])
        doc+=[f'## {DISPLAY[task]} 的新样本',""]
        doc+=appendix(task,FRESH,results[task]["trials"])
        doc+=table(["逐例独立进程","复测条数","判定变化","记录变化"],
            [[f'[{k}](confirm/{task}/fresh/{k}.json)',r["rows"],len(r["changed_decisions"]),
                len(r["changed_details"])] for k,r in results[task]["confirmation"].items()])
    return "\n".join(doc)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--write",action="store_true")
    output=HERE/"MATRIX.md"
    content=render()
    if parser.parse_args().write:
        with output.open("x",encoding="utf8",newline="\n") as stream:
            stream.write(content)
    if output.read_text(encoding="utf8")!=content:
        raise ValueError("Table is not reproducible")
    print("Matched control records verified")
