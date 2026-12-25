"""Expose the matched raw evidence next to a post-hoc reading, without changing scores."""
from collections import Counter
import argparse

from .generate import HERE, FRESH, TASKS, read_json, save, digest
from .matrix import DISPLAY, rel, marks, table, path_for

QUALITY={"direct":"直接","indirect":"间接","insufficient":"不足"}


def build():
    data=read_json(HERE/"summary.json")
    interpretation=read_json(HERE/"findings.json")
    expected=set()
    report={}
    doc=["# 新组中，哪些证据直接指向了被修改的关系","",
         "以下是根据[事先登记的分级](INTERPRETATION.md)对已冻结结果的阅读。每行对应一个错例。"
         "分级是报告撰写者对原始证据的判断，独立于程序的自动判分。原始判分见[逐例表](MATRIX.md)。",
         "记录链接依次给出母版、相近对照与错例。m4 只有一个正确参照。所有检出项的原文见[证据摘录](support.json)。",""]
    for t in TASKS:
        doc.extend([f"## {DISPLAY[t]}",""])
        table_rows=[]
        rollup=[]
        for key,score in data[t]["trials"].items():
            path=path_for(t,FRESH,key)
            observations=read_json(path)["rows"]
            labels=Counter()
            matched=0
            for f,d in score["details"].items():
                code="/".join([t,key,f])
                expected.add(code)
                judgement=interpretation[code]
                label=judgement["grade"]
                if (label not in QUALITY or bool(d["hit"])==(label=="insufficient")
                    or not judgement["reason"].strip()):
                    raise ValueError("Claim exceeds evidence for "+code)
                chosen=judgement["checks"]
                if (not set(chosen).issubset(d["supported_by_both"])
                    or bool(chosen)!=(label!="insufficient")):
                    raise ValueError("Missing or unsupported attribution for "+code)
                if d["control"]!="base":
                    matched+=int(d["hit"])
                labels[label]+=1
                keys=list(dict.fromkeys(["base",d["control"],f]))
                focus=set(d["canonical"]+d["matched"]+d["failed_on_correct_too"])
                for k in keys:
                    focus.update(i["check"] for i in observations[k]["checks"] if i["status"]!="passed")
                if not focus:
                    focus={x["check"] for x in observations[f]["checks"]}
                excerpts={k:[x for x in observations[k]["checks"] if x["check"] in focus] for k in keys}
                report[code]=dict(**judgement,evidence=d,raw=excerpts,path=rel(path),sha256=digest(path))
                links=" · ".join(f"[{c}]({rel(path)}#L{marks(path)[c]})" for c in keys)
                table_rows.append([key,links,QUALITY[label],"、".join(chosen) or "无",judgement["reason"]])
            n=sum(d["control"]!="base" for d in score["details"].values())
            rollup.append([key,f"{matched}/{n}",*[labels[x] for x in QUALITY]])
        doc+=table(["程序","有独立改写对照的严格检出","直接","间接","不足"],rollup)
        doc+=table(["程序","记录","证据","引用的区分项","能说明什么"],table_rows)
    if expected!=set(interpretation):
        raise ValueError("Unexpected or missing interpretations")
    return report,"\n".join(doc)


def verify():
    data,content=build()
    if data!=read_json(HERE/"support.json") or content!=(HERE/"EVIDENCE.md").read_text(encoding="utf8"):
        raise ValueError("Evidence note does not match raw observations")
    return data


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--write",action="store_true")
    if parser.parse_args().write:
        data,md=build()
        save(HERE/"support.json",data)
        with (HERE/"EVIDENCE.md").open("x",encoding="utf8",newline="\n") as file:
            file.write(md)
    print(len(verify()),"interpretations checked")
