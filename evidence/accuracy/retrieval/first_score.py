"""Recompute frozen initial reading lists, word caps, question coverage and course evidence."""
from collections import Counter, defaultdict
import argparse
import json
import math
from pathlib import Path
from random import Random

from evidence.paper_search.qasper import ARCHIVE
from paperflow.catalog import ROOT, read, sha
from paperflow.quality import first_read as fr, sections
from . import metrics as m, section_score
from .metrics import check

HERE = Path(__file__).resolve().parent
COURSE = ("forecast","dkd","simvp","tdgnn")
FILES = ("FIRST_READ.md","first_run.py","first_score.py","metrics.py","cache.py","section_score.py")
ROLES = {"e":"experiment","m":"method","o":"other"}


def code():
    files = [HERE/name for name in FILES]+[Path(fr.__file__),Path(sections.__file__),ROOT/"paper_search.py",
                                         ROOT/"evidence/paper_search/qasper.py"]
    return {path.name:sha(path) for path in files}


def valid_hash(value):
    return isinstance(value,str) and len(value)==64 and all(q in "0123456789abcdef" for q in value)


def validate(data,part):
    expected = (623,1514) if part=="confirm" else (888,2098)
    check(data["part"]==part and data["code"]==code() and data["archive"]==ARCHIVE
          and (data["papers"],data["questions"])==expected and 0<data["eligibility"]<=expected[0]
          and valid_hash(data["index"]) and 0 < data["cost"] <= data["initial"],"Changed training or code")
    check(data["features"]==list(fr.NAMES),"Changed first-read features")
    fr.order(data["weights"],[[1.]*len(fr.NAMES)])
    for w,reference,computed,grad in zip(data["weights"],data["observed"],data["estimated"],
                                          data["gradient"],strict=True):
        check(all(map(math.isfinite,(reference,computed,grad)))
              and abs(computed-reference+4*w-grad)<1.e-9 and abs(grad)<1.e-6,"Training did not converge")


def validate_lists(data,folder,part):
    path = folder/("first-"+part+"-model.json")
    validate(read(path),part)
    check(data["part"]==part and data["code"]==code() and sha(path)==data["model"]==sha(HERE/path.name)
          and len(data["corpus"])==(183 if part=="confirm" else 281)
          and set(data["course"])==(set(COURSE) if part=="dev" else set()),"List inputs changed")
    for collection in ("corpus","course"):
        for row in data[collection].values():
            roles = [ROLES[t] for t in row["groups"]]
            check(row["choices"]==fr.select(roles,row["lengths"],row["scores"],row["cues"])
                  and valid_hash(row["body"]), "Selection changed")
            size = lambda key: sum(row["lengths"][i] for i in row["choices"][key])
            check(size("C")<=size("U"),"Per-paper word cap exceeded")


def within(rows,condition):
    return {k:v for k,v in rows.items() if condition(len(v["lengths"]))}


def costs(data):
    return {arm:dict(papers=len(data),slots=sum(len(v["choices"][arm]) for v in data.values()),
                     words=sum(sum(v["lengths"][i] for i in v["choices"][arm]) for v in data.values()))
            for arm in fr.ARMS}


def hit(indices,truth,field):
    chosen=set(indices)
    return (bool(chosen.intersection(truth["any_of"])) if field=="any_of" else
            any(chosen.issuperset(complete) for complete in truth["sets"]))


def tally(documents,records,field):
    hits = Counter()
    gains,losses = Counter(),Counter()
    by_paper = defaultdict(Counter)
    pairs = ("RU","CU","BJ","TJ")
    for r in records:
        name=r["paper"]
        if name not in documents or not r[field]:
            continue
        choice = documents[name]["choices"]
        outcomes = {a:int(hit(choice[a],r,field)) for a in fr.ARMS}
        hits.update(outcomes)
        for pair in pairs:
            a,b = pair
            gains[pair] += int(outcomes[a]>outcomes[b])
            losses[pair] += int(outcomes[a]<outcomes[b])
            by_paper[name][pair] += outcomes[a]-outcomes[b]
        by_paper[name]["n"] += 1
    totals = [(v["n"],*(v[k] for k in pairs)) for v in by_paper.values()]
    n = sum(t[0] for t in totals)
    check(n>0 and all(0<=hits[a]<=n for a in fr.ARMS), "Empty responses")
    draws = {k:[] for k in pairs}
    rng=Random(8826473)
    for _ in range(2000):
        cols = list(map(sum,zip(*rng.choices(totals,k=len(totals)))))
        for name,score in zip(pairs,cols[1:],strict=True):
            draws[name].append(100*score/cols[0])
    effects = {}
    for key,values in draws.items():
        a,b = key
        check(hits[a]-hits[b]==gains[key]-losses[key],"Wrong pairing")
        values.sort()
        effects[key]=dict(gained=gains[key],lost=losses[key],pp=round(100*(hits[a]-hits[b])/n,4),
                           bounds=[m.percentile(values,p) for p in (.025,.975)])
    return dict(n=n,papers=len(by_paper),hits=dict(hits),comparisons=effects)


def course(data):
    books,old = section_score.validated(HERE)
    saved = read(HERE/"sections-locations.json")
    check(saved==section_score.records(books,old,saved,False),"Source anchors changed")
    check(read(HERE/"sections-scores.json")["locations"]==sha(HERE/"sections-locations.json"),"Locations changed")
    totals = {key:dict(n=0,hits=Counter(),papers={}) for key in ("reference","additional","p0")}
    for name in COURSE:
        doc,orig=data[name],books[name]
        check(doc["paper"]==orig["paper"] and doc["card"]==orig["card"]
              and [ROLES[x] for x in doc["groups"]]==orig["roles"] and all(q<=130 for q in doc["lengths"])
              and set(doc["choices"]["J"])=={i for r in orig["slots"]["J"] for i in r},"PDF version or spread changed")
        for tag,counts in totals.items():
            targets=[r for r,label in zip(saved[name],section_score.classify(saved[name]),strict=True)
                     if (tag=="p0" and r["source"].startswith("p0_live/")) or label==tag]
            hits={k:[i for i,s in enumerate(targets) if set(s["ids"]).intersection(doc["choices"][k])]
                  for k in fr.ARMS}
            counts["n"]+=len(targets)
            counts["papers"][name] = dict(n=len(targets),hits=hits)
            counts["hits"].update({k:len(s) for k,s in hits.items()})
    check([v["n"] for v in totals.values()]==[20,5,10],"Course grouping changed")
    for v in totals.values():
        v["hits"]=dict(v["hits"])
    return dict(costs=costs(data),coverage=totals)


def score(part,folder):
    lists=folder/("first-"+part+"-lists.json")
    data=read(lists)
    validate_lists(data,folder,part)
    check(sha(lists)==sha(HERE/lists.name),"Publish all lists before reading labels")
    source=HERE/(part+".jsonl")
    check(sha(source)==read(HERE/(part+"-freeze.json"))["records"],"Answers changed")
    records=m.records(source)
    m.check_records(records)
    papers=data["corpus"]
    check({k:len(r["lengths"]) for k,r in papers.items()}=={r["paper"]:r["n"] for r in records},
          "Unmatched paper list or size")
    result=dict(inputs=sha(lists),labels=sha(source))
    for key,group in (("all",papers),("long",within(papers,lambda n:n>15))):
        result[key]=dict(costs=costs(group),**{field:tally(group,records,field) for field in ("any_of","sets")})
    if part=="dev":
        result["course"]=course(data["course"])
    return result


def recommendation(results):
    qa = all(r["all"][field]["hits"][k]-r["all"][field]["hits"]["U"]>=int(field=="any_of")
             for r in results for field in ("any_of","sets") for k in ("R","C"))
    course_table=results[1]["course"]["coverage"]
    ref=course_table["reference"]
    extra=course_table["additional"]["hits"]
    pdf=(ref["hits"]["B"]>ref["hits"]["J"] and extra["B"]>=extra["J"] and all(
         set(ref["papers"][k]["hits"]["J"])<=set(ref["papers"][k]["hits"]["B"]) for k in COURSE[:2]))
    return dict(qa=qa,course=pdf)


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root",type=Path,default=HERE)
    p.add_argument("--part",choices=("confirm","dev"))
    p.add_argument("--step",choices=("model","lists","score"),default="score")
    p.add_argument("--write",action="store_true")
    args=p.parse_args()
    outcomes=[]
    for key in ([args.part] if args.part else ["confirm","dev"]):
        path=args.root/("first-"+key+"-")
        if args.step=="model":
            validate(read(Path(str(path)+"model.json")),key)
            print(key,"model verified")
        elif args.step=="lists":
            validate_lists(read(Path(str(path)+"lists.json")),args.root,key)
            print(key,"all lists verified")
        else:
            result=score(key,args.root)
            out=Path(str(path)+"score.json")
            if args.write and not out.exists():
                with out.open("x",encoding="utf-8",newline="\n") as f:
                    json.dump(result,f,allow_nan=False,indent=2)
                    f.write("\n")
            check(read(out)==result,"Inconsistent counts")
            outcomes.append(result)
            print(key,result["all"]["any_of"]["hits"],result["all"]["sets"]["hits"])
            print("same word cap",result["all"]["any_of"]["comparisons"]["CU"])
            if key=="dev":
                print({n:v["hits"] for n,v in result["course"]["coverage"].items()})
    if len(outcomes)==2:
        print(recommendation(outcomes))
