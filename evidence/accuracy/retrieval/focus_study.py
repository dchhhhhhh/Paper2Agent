"""Audit overlap-aware swaps with direct per-token unions. Score only a published list."""
import argparse
import json
from pathlib import Path

from paperflow.catalog import ROOT, read, sha
from paperflow.quality import first_read as first, focus
from paperflow.store import signature
from paper_search import normalize, windows
from . import section_score
from .metrics import check

HERE = Path(__file__).resolve().parent
CASES = ("forecast","dkd","simvp","tdgnn")
KINDS = ("method","training","evaluation")
EARLIER = HERE/"first-dev-lists.json"
MANIFEST = HERE/"focus-lists.json"


def source():
    paths = [Path(focus.__file__),Path(__file__),Path(first.__file__),HERE/"FOCUS.md",
             EARLIER,HERE/"sections-course.json", HERE/"section_score.py", ROOT/"paper_search.py"]
    return {p.name:sha(p) for p in paths}


def questions():
    # Load numeric paper metadata only. No answer span, draft or reference model is an input.
    books=read(HERE/"sections-course.json")
    inputs=read(EARLIER)["course"]
    for name in CASES:
        a,b=books[name],inputs[name]
        check(a["paper"]==b["paper"] and [k[0] for k in a["roles"]]==list(b["groups"]),"Sections changed")
        yield name, (a["positions"],b["lengths"],b["groups"],b["cues"],b["choices"]["J"])


def render():
    return dict(files=source(),papers={name:{k:focus.refine(*inputs,k) for k in focus.VARIANTS}
                                        for name,inputs in questions()})


def coverage(params, mode, decision):
    """Reconstruct the exact covered set and the point gain after each change."""
    offsets,sizes,roles,features,start=params
    minimum,density=focus.policy(roles,start,features,mode)
    limit=sum(sizes[i] for i in start)

    def union(ids):
        visited={}
        for i in ids:
            page,offset=offsets[i]
            for j in range(offset,offset+sizes[i]):
                visited[page,j]=max(visited.get((page,j),0),density[i])
        cost=sum(sizes[i] for i in ids)
        check(cost<=limit and all(sum(roles[i]==k for i in ids)>=v for k,v in minimum.items()),
              "Unreadable budget or missing coverage")
        return sum(visited.values()),len(visited),cost
    rows=set(start)
    prev=union(rows)
    check(len(decision["changes"])<=30,"Excessive steps")
    for event in decision["changes"]:
        i,j=event["remove"],event["add"]
        check(i in rows and j not in rows,"Unmatched swap")
        rows=(rows-{i})|{j}
        after=union(rows)
        check(event["gain"]==after[0]-prev[0]>0 and event["extra_words"]==after[1]-prev[1]
              and event["saved"]==prev[2]-after[2],"Swap utility or cost changed")
        prev=after
    check(sorted(rows)==decision["selected"] and len(rows)==len(start),"Wrong endpoint")
    return dict(slots=len(rows), swaps=len(decision["changes"]), unique=prev[1], cost=prev[2],
                method=sum(roles[i]=="m" for i in rows),experiment=sum(roles[i]=="e" for i in rows))


def verify(packet):
    check(packet==render(),"Reading list or code changed")
    return {name:{k:coverage(args,k,packet["papers"][name][k]) for k in focus.VARIANTS}
            for name,args in questions()}


def locate():
    """Use the approved local PDFs only after the reading lists are frozen."""
    from task_input import load_plan
    from paper_analysis import read_paper
    books,old=section_score.validated(HERE)
    original=read(HERE/"sections-locations.json")
    check(original==section_score.records(books,old,original,True),"Old anchors changed")
    records={}
    for name in CASES[1:]:
        draft=ROOT/"evidence/generalization"/name/"draft.json"
        data=read(draft)
        path=ROOT/"examples/reproducebench"/name/"task.json"
        pages=read_paper(load_plan(path))
        parts=list(windows(pages))
        results=[]
        for label in KINDS:
            item=data[label]
            page,s=item["page"],normalize(item["anchor"]).casefold()
            check(s and 1<=page<=len(pages) and s in normalize(pages[page-1]).casefold(),"Invalid archived quote")
            ids=[i for i,p in enumerate(parts) if p.page==page and s in p.text.casefold()]
            results.append(dict(kind=label,key=signature([page,s]),ids=ids))
        records[name]=dict(source=sha(draft),requirements=results)
    return records


def rows(name,recs,extra):
    labels=[]
    seen=set()
    claimed=set()
    for r,tag in zip(recs,section_score.classify(recs),strict=True):
        seen.add(r["key"])
        claimed.update(r["ids"])
        if tag in ("reference","additional"):
            labels.append((tag, r["ids"]))
        if r["source"].startswith("p0_live/"):
            labels.append(("p0",r["ids"]))
    if name=="forecast":
        return labels
    draft=ROOT/"evidence/generalization"/name/"draft.json"
    check(extra[name]["source"]==sha(draft),"Draft changed")
    for kind,r in zip(KINDS,extra[name]["requirements"],strict=True):
        item=read(draft)[kind]
        check(r["kind"]==kind and r["key"]==signature([item["page"],normalize(item["anchor"]).casefold()]),
              "Different source quote")
        positions=read(HERE/"sections-course.json")[name]["positions"]
        check(all(type(i) is int and 0<=i<len(positions) and positions[i][0]==item["page"] for i in r["ids"]),
              "Wrong page for draft evidence")
        labels.append((kind,r["ids"]))
        category=("absent" if not r["ids"] else "duplicate" if r["key"] in seen else
                  "overlap" if claimed.intersection(r["ids"]) else "separate")
        labels.append((category,r["ids"]))
        claimed.update(r["ids"])
        seen.add(r["key"])
    return labels


def score(packet,extra):
    measures=verify(packet)
    prior=read(HERE/"sections-locations.json")
    check(sha(HERE/"sections-locations.json")==read(HERE/"sections-scores.json")["locations"],"Anchors changed")
    targets={name:rows(name,prior[name],extra) for name in CASES}
    summary={}
    for tag in ("reference","additional","p0",*KINDS,"absent","duplicate","overlap","separate"):
        total=0
        groups={}
        for name,params in questions():
            items=[ids for t,ids in targets[name] if t==tag]
            check(all(len(set(ids))==len(ids) and all(0<=i<len(params[0]) for i in ids) for ids in items),
                  "Invalid reference position")
            total+=len(items)
            groups[name]={k:[j+1 for j,ids in enumerate(items) if set(v["selected"]).intersection(ids)]
                          for k,v in packet["papers"][name].items()}
        aggregate={}
        for k in focus.VARIANTS:
            count=lambda method, name:set(groups[name][method])
            hits=sum(len(g[k]) for g in groups.values())
            gained=sum(len(count(k,s)-count("J",s)) for s in groups)
            lost=sum(len(count("J",s)-count(k,s)) for s in groups)
            aggregate[k]=dict(hits=hits,gained=gained,lost=lost)
        summary[tag]=dict(n=total,papers=groups,comparisons=aggregate)
    check([summary[t]["n"] for t in ("reference","additional","p0",*KINDS)]==[20,5,10,3,3,3]
          and sum(summary[t]["n"] for t in ("absent","duplicate","overlap","separate"))==9,
          "Coverage denominator changed")
    control=read(HERE/"first-dev-score.json")["course"]["coverage"]
    for tag in ("reference","additional","p0"):
        check(summary[tag]["comparisons"]["J"]["hits"]==control[tag]["hits"]["J"],"Baseline changed")
    cost={k:{field:sum(v[k][field] for v in measures.values()) for field in measures["dkd"][k]}
          for k in focus.VARIANTS}
    return dict(lists=sha(MANIFEST),supplement=signature(extra),work=measures,totals=cost,labels=summary)


def save(path, data, persist):
    if persist and not path.exists():
        path.parent.mkdir(parents=True,exist_ok=True)
        with path.open("x", encoding="utf8", newline="\n") as f:
            json.dump(data,f,indent=2,allow_nan=False)
            f.write("\n")
    check(read(path)==data, "Report changed: "+path.name)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root",type=Path,default=HERE)
    p.add_argument("--write",action="store_true")
    p.add_argument("--lists",action="store_true")
    p.add_argument("--pdf",action="store_true")
    a=p.parse_args()
    local=a.root/MANIFEST.name
    packet=render()
    verify(packet)
    save(local,packet,a.write)
    if a.lists:
        print("Verified all swaps",sha(local))
    else:
        check(sha(local)==sha(MANIFEST),"First publish the selected reading lists")
        refs=a.root/"focus-other.json"
        if a.pdf:
            save(refs,locate(),a.write)
        report=score(packet,read(refs))
        save(a.root/"focus-score.json",report,a.write)
        print(report["totals"])
        for tag,data in report["labels"].items():
            print(tag,data["n"],{k:t["hits"] for k,t in data["comparisons"].items()})
