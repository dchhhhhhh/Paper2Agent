"""Compare every attempt. Neither selection nor repair consumes these numbers."""
from .generate import (ARMS, CONTROL, TRACED, POSITIVE, FOCUS, TARGET, PARENT, HERE, discovery,
                       read_json, save, digest)
from .run import (BASE, OLD, COLLECTIONS, approved, accepted, path, cases, sealed, validate)
from verifier_quality import evaluate


def observations(root,stage,key):
    if stage in OLD and key==BASE:
        p=(discovery.HERE/"run"/(PARENT+".json") if stage=="holdout" else
           discovery.HERE/"breadth"/stage/(PARENT+".json"))
        info=read_json(p)
        if info["sha256"]!=digest(approved(BASE)):
            raise ValueError("Unexpected parent code")
        return info["rows"]
    obs=read_json(path(root,stage,key))
    name=accepted()[0] if stage=="fresh" else None
    stamp=digest(approved(name)) if name else None
    if (obs["stage"],obs["arm"],obs["sha256"],obs["panel"],obs["panel_sha256"])!=(
        stage,key,digest(approved(key)),name,stamp):
        raise ValueError("Wrong measurement")
    return obs["rows"]


def question(rows,k):
    return next((item["status"] for item in rows[k]["checks"] if item["check"]==TARGET),
                "inconclusive")


def single(root,key):
    stages={}
    positives={}
    fresh={}
    caught=set()
    released=set()
    correct_pass=set()
    correct_reject=set()
    for stage in COLLECTIONS:
        data=observations(root,stage,key)
        for row in data.values():
            if "error" not in row:
                validate(row["checks"])
        meta=cases(stage)
        stats=evaluate(meta,data)
        stages[stage]=stats
        if stage=="holdout":
            positives={k:data[k]["status"] for k in POSITIVE}
        if stage in OLD:
            for k,record in meta.items():
                name=stage+"/"+k
                s=data[k]["status"]
                if record["label"]=="incorrect":
                    if stats["paired"][k]:
                        caught.add(name)
                    if s=="passed":
                        released.add(name)
                elif s=="passed":
                    correct_pass.add(name)
                elif s=="failed":
                    correct_reject.add(name)
        else:
            base=next(iter(meta))
            good=[k for k,v in meta.items() if v["label"]=="correct"]
            target=[k for k in FOCUS if k in meta]
            q={k:question(data,k) for k in meta}
            pairs=[k for k in target if q[base]=="passed" and q[k]=="failed"]
            extra=stats["status"].get("m4")
            fresh=dict(question=q,paired=pairs,untargeted_control=extra,
                target_count=len(target),target_hits=len(pairs),
                target_pass=sum(q[k]=="passed" for k in target),
                target_hold=sum(q[k]=="inconclusive" for k in target),
                unpaired_rejection=sum(q[k]=="failed" and k not in pairs for k in target),
                correct_count=len(good),correct_pass=sum(data[k]["status"]=="passed" for k in good),
                correct_reject=sum(data[k]["status"]=="failed" for k in good),
                correct_hold=sum(data[k]["status"]=="inconclusive" for k in good),
                other_failures=int(extra=="failed"))
    return dict(controls=positives,repaired=all(v=="passed" for v in positives.values()),
                old_correct_pass=sorted(correct_pass),old_false_reject=sorted(correct_reject),
                old_paired=sorted(caught),old_released=sorted(released),
                errors=sum(v["errors"] for v in stages.values()),new=fresh,panels=stages)


def summarize(root=HERE/"run"):
    sealed()
    all_runs={key:single(root,key) for key in (BASE,*ARMS)}
    for rec in all_runs.values():
        rec["lost"]=sorted(set(all_runs[BASE]["old_paired"])-set(rec["old_paired"]))
        rec["new_releases"]=sorted(set(rec["old_released"])-set(all_runs[BASE]["old_released"]))
    totals={}
    for group,arms in (("original",[BASE]),("outcomes",CONTROL),("traces",TRACED)):
        rows=[all_runs[arm] for arm in arms]
        fresh={k:sum(x["new"][k] for x in rows) for k,v in rows[0]["new"].items() if type(v)==int}
        totals[group]=dict(programs=len(rows),repaired=sum(x["repaired"] for x in rows),
            preserved=sum(not x["lost"] for x in rows),errors=sum(x["errors"] for x in rows),
            old={k:sum(len(x[k]) for x in rows) for k in ("old_correct_pass","old_false_reject",
                    "old_paired","old_released","lost","new_releases")},new=fresh)
    return dict(panel=accepted()[0],results=all_runs,totals=totals)


if __name__=="__main__":
    scores=summarize()
    save(HERE/"summary.json",scores)
    for arm,r in scores["results"].items():
        print(arm,r["repaired"],"old",len(r["old_correct_pass"]),len(r["old_paired"]),"lost",r["lost"],
              "new",r["new"]["correct_pass"],r["new"]["target_hits"],r["new"]["question"],
              "errors",r["errors"])
