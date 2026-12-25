"""Generate a drill-down table from the sealed candidates and independent test results."""
import argparse
from .generate import HERE,TASKS,HISTORY,BASE,FRESH,programs,read_json
from .results import check_seal,summarize
from .experiment import panel


def cell(stats,k,c):
    verdict=stats["status"][k]
    if c["label"]=="correct":
        return {"passed":"过","failed":"误拒","inconclusive":"待"}[verdict]
    if stats["paired"][k]:
        return "检"
    return {"passed":"误放","failed":"无配对","inconclusive":"待"}[verdict]


def table(header,rows):
    def to_row(items):
        return "| "+" | ".join(str(v).replace("|","\\|").replace("\n"," ") for v in items)+" |"
    return [to_row(header),to_row(["---"]*len(header)),*(to_row(r) for r in rows),""]


def render():
    decision=check_seal()["selection"]
    results=summarize()
    if results!=read_json(HERE/"summary.json"):
        raise ValueError("Recorded result mismatch")
    out=["# 每份修订保住了哪些检查","",
         "过表示所有检查通过。检表示母版的某项检查通过、同一项在单错变体失败。待表示证据不足。"
         "误放与误拒按完整状态统计。链接给出每个样本的逐项证据。新组只用于评价。",""]
    for t,d in decision.items():
        keys=programs(t)
        out+=["## "+t+" · 历史回归","",
              "原程序为 "+d["previous"]+"，本轮采用 "+d["candidate"]+"。原程序在表中标为 old。",""]
        summary=[]
        links=[]
        samples=[]
        for key,trial in d["history"].items():
            s=trial["counts"]
            summary.append([key,f'{s["accepted"]}/{s["correct"]}',s["false_reject"],s["hold"],
                f'{s["hits"]}/{s["incorrect"]}',s["released"],s["missing"],
                f'{s["links"]-s["lost"]}/{s["links"]}',s["new"],"是" if s["eligible"] else "否"])
            for stage,p in trial["panels"].items():
                for relation,title in (("lost","失去"),("added","新增"),("missing","缺项")):
                    for k,checks in p[relation].items():
                        links.append([key,f'[{stage}/{k}](run/{t}/{stage}/{key}.json)',title,"、".join(checks)])
        out+=table(["程序","正确放行","误拒","正确待核","配对检出","误放","缺项","配对项保留","新增项","达标"],summary)
        if links:
            out+=table(["程序","样本","变化","检查名"],links)
        else:
            out+=["没有缺项或配对项变化。",""]
        for s in HISTORY:
            _,meta=panel(t,s)
            for name,c in meta.items():
                trial=[cell(d["history"][k]["panels"][s],name,c) for k in keys]
                if len(set(trial))>1 or any(v not in ("检","过") for v in trial):
                    samples.append([s+"/"+name,c["description"],
                        *(f'[{v}](run/{t}/{s}/{k}.json)' for v,k in zip(trial,keys))])
        if samples:
            out+=["### 尚有待核、错判或发生变化的历史结论",""]
            out+=table(["样本","说明",*keys],samples)
        out+=["## "+t+" · 另留实现",""]
        _,meta=panel(t,FRESH)
        fresh=results[t]["trials"]
        entries=[]
        for name,c in meta.items():
            row=[name,"正确" if c["label"]=="correct" else "错误",c["description"]]
            for k in keys:
                p=fresh[k]["panels"][FRESH]
                row.append(f'[{cell(p,name,c)}](run/{t}/fresh/{k}.json)')
            entries.append(row)
        out+=table(["样本","预期","说明",*keys],entries)
        pairs=[]
        for k in keys:
            p=fresh[k]["panels"][FRESH]
            for name,hits in p["paired"].items():
                pairs.append([k,name,"、".join(hits) or "无","、".join(p["lost"].get(name,[])) or "无"])
        out+=table(["程序","单错变体","配对项","相对原版失去的配对项"],pairs)
        out+=["### 候选与原版的新进程复核",""]
        out+=table(["程序","已执行","逐项状态改变的样本","原始记录变化的样本"],
                   [[f'[{k}](confirm/{t}/fresh/{k}.json)',check["rows"],
                     "、".join(check["changed_decisions"]) or "无","、".join(check["changed_details"]) or "无"]
                     for k,check in results[t]["confirmation"].items()])
    return "\n".join(out)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--write",action="store_true")
    args=p.parse_args()
    dest=HERE/"MATRIX.md"
    value=render()
    if args.write:
        with dest.open("x",encoding="utf8",newline="\n") as f:
            f.write(value)
    if dest.read_text(encoding="utf8")!=value:
        raise ValueError("Changed table")
    print("Reconstructed comparison and record links")
