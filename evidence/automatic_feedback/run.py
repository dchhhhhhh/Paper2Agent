"""Score feedback from automatic locations against exactly the same published cases."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import random
from .generate import (HERE, ARMS, ROOT, Path, earlier, folder, digest, plan, locate,
                       save, read_json, apply_edits, sha)
from evidence.observation_repair import report as previous, run as control, audit as original
from evidence.retained_checks.experiment import source_record, isolated, inspect_source
from verifier_quality import evaluate


def verify_program(k,expected=None):
    f=folder(k)/"verifier.py"
    receipt=dict(sha256=digest(f),imports=inspect_source(f.read_text(encoding="utf8")))
    meta=read_json(folder(k)/"freeze.json")
    old=earlier.parent()
    if (meta["artifact_sha256"]!=receipt["sha256"] or meta["prior_sha256"]!=sha(old) or
            apply_edits(old,meta["reply"]["edits"]).encode()!=f.read_bytes()):
        raise ValueError("Unexpected patch")
    path=folder(k)/"review.json"
    if expected is not None:
        if receipt["sha256"]!=expected:
            raise ValueError("Review hash mismatch")
        save(path,receipt)
    if read_json(path)!=receipt:
        raise ValueError("Source not reviewed")
    return f


def inputs():
    if plan()!=read_json(HERE/"plan.json") or locate()!=read_json(HERE/"feedback.json"):
        raise ValueError("Trace or input differs")
    calls=[x for x in read_json(HERE/"calls.json") if x["status"]=="completed"]
    if (len(calls)!=len(ARMS) or {x["id"] for x in calls}!=set(ARMS)
        or len({x["prompt_sha256"] for x in calls})!=1):
        raise ValueError("Unmatched requests")
    for x in calls:
        meta=read_json(folder(x["id"])/"freeze.json")
        if any(meta[k]!=x[k] for k in ("id","stage","prompt_sha256","response_sha256","artifact_sha256")):
            raise ValueError("Unmatched output")
        verify_program(x["id"])


def models(stage):
    if stage=="fresh":
        return control.approved(control.accepted()[0])
    if stage=="holdout":
        return Path(control.previous.cases().__file__)
    return Path(control.historical(stage).__file__)


def metadata(stage,key):
    return dict(program=source_record(verify_program(key)),models=source_record(models(stage)))


def collect(root,jobs):
    inputs()
    pending=[]
    for stage in control.COLLECTIONS:
        names=list(control.cases(stage))
        for key in ARMS:
            path=root/stage/(key+".json")
            if path.exists():
                raise FileExistsError(path)
            meta=metadata(stage,key)
            rows=dict.fromkeys(names)
            order=list(names)
            random.Random(472).shuffle(order)
            for name in order:
                pending.append((name,rows,path,meta))
    def trial(item):
        name,_,_,meta=item
        return isolated(dict(**meta,cases=[name]))[name]
    with ThreadPoolExecutor(max_workers=jobs) as pool:
        for (name,rows,p,meta),result in zip(pending,pool.map(trial,pending)):
            if not result.get("error"):
                control.validate(result["checks"])
            rows[name]=result
            if all(rows.values()):
                p.parent.mkdir(parents=True,exist_ok=True)
                save(p,dict(**meta,rows=rows))
                print(p.parent.name,p.stem,len(rows),"errors",sum("error" in r for r in rows.values()),flush=True)


def read(root,k,stage):
    if k not in ARMS:
        return previous.observations(control.HERE/"run",stage,k)
    rec=read_json(root/stage/(k+".json"))
    if metadata(stage,k)!={name:rec[name] for name in ("program","models")}:
        raise ValueError("Trial mismatch")
    return rec["rows"]


def analyze(root,k):
    stages={}
    old={"old_paired":[],"old_released":[],"old_correct_pass":[],"old_false_reject":[]}
    for s in control.COLLECTIONS:
        meta=control.cases(s)
        rows=read(root,k,s)
        if list(rows)!=list(meta):
            raise ValueError("Wrong order or cases")
        for rec in rows.values():
            if "error" not in rec:
                control.validate(rec["checks"])
        stats=evaluate(meta,rows)
        stages[s]=stats
        if s=="holdout":
            repaired=all(rows[n]["status"]=="passed" for n in earlier.POSITIVE)
        if s in control.OLD:
            for n,m in meta.items():
                state=rows[n]["status"]
                tag=s+"/"+n
                if m["label"]=="incorrect":
                    if stats["paired"][n]:
                        old["old_paired"].append(tag)
                    if state=="passed":
                        old["old_released"].append(tag)
                elif state=="passed":
                    old["old_correct_pass"].append(tag)
                elif state=="failed":
                    old["old_false_reject"].append(tag)
        else:
            active=[n for n in earlier.FOCUS if n in meta]
            hits=[n for n in active if earlier.TARGET in stats["paired"][n]]
            extra=stats["status"]["m4"]
            hold=[n for n in active if previous.question(rows,n)=="inconclusive"]
            released=[n for n in active if previous.question(rows,n)=="passed"]
            passed=stats["raw"]["correct"]["passed"]
    return dict(repaired=repaired,**{key:sorted(v) for key,v in old.items()},hits=hits,
                correct_pass=passed,non_target=extra,target_hold=hold,target_pass=released,
                panels=stages,errors=sum(r["errors"] for r in stages.values()))


def summarize(root=HERE/"run"):
    inputs()
    benchmark=read_json(control.HERE/"summary.json")["results"]
    results={k:analyze(root,k) for k in (*benchmark,*ARMS)}
    for k,r in results.items():
        base=results[control.BASE]
        r["lost"]=sorted(set(base["old_paired"])-set(r["old_paired"]))
        r["new_releases"]=sorted(set(r["old_released"])-set(base["old_released"]))
        if k in benchmark:
            v=benchmark[k]
            if (any(v[key]!=r[key] for key in ("repaired","old_paired","old_released","lost",
                  "new_releases","old_correct_pass","old_false_reject","panels","errors"))
                or v["new"]["paired"]!=r["hits"] or v["new"]["correct_pass"]!=r["correct_pass"]
                or v["new"]["untargeted_control"]!=r["non_target"]):
                raise ValueError("New scoring cannot reproduce the original")
        r["regression_pass"]=bool(r["repaired"] and not r["lost"] and not r["new_releases"]
               and r["correct_pass"]==3 and len(r["hits"])==3
               and r["non_target"]!="failed" and not r["errors"])
    totals={}
    for name,group in (("original",[control.BASE]),("A",earlier.CONTROL),("B",earlier.TRACED),("C",ARMS)):
        trials=[results[k] for k in group]
        sums={v:sum(len(z[v]) for z in trials) for v in ("old_paired","old_released","old_correct_pass",
               "old_false_reject","lost","new_releases","hits","target_pass","target_hold")}
        sums.update({v:sum(z[v] for z in trials) for v in ("regression_pass","errors","repaired","correct_pass")})
        sums["n"]=len(trials)
        totals[name]=sums
    return dict(results=results,totals=totals)


def inventory():
    sources=[p for p in HERE.rglob("*") if p.is_file() and p.suffix in (".py",".json") and p.name!="records.json"]
    sources.append(ROOT/"evidence"/"retained_checks"/"experiment.py")
    return {p.relative_to(ROOT).as_posix():digest(p) for p in sorted(sources)}


def verify():
    original.verify()
    if inventory()!=read_json(HERE/"records.json") or summarize()!=read_json(HERE/"summary.json"):
        raise ValueError("Archive changed")
    return len(ARMS)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("action",choices=("approve","run","archive","verify","compare"))
    p.add_argument("items",nargs="*")
    p.add_argument("--jobs",type=int,default=2,choices=range(1,5))
    p.add_argument("--root",type=Path,default=HERE/"run")
    opt=p.parse_args()
    if opt.action=="approve":
        for item in opt.items:
            verify_program(*item.split("/"))
    elif opt.action=="run":
        collect(opt.root,opt.jobs)
    elif opt.action=="compare":
        if summarize(opt.root)!=read_json(HERE/"summary.json"):
            raise ValueError("Outcomes differ")
        print("Same scores")
    else:
        if opt.action=="archive":
            data=summarize()
            save(HERE/"summary.json",data)
            save(HERE/"records.json",inventory())
            for k,v in data["totals"].items():
                print(k,v)
        print("Reconstructed",verify(),"automatic-feedback repairs")
