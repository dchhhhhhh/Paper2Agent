"""Read the two disjoint gradient experiments and keep inactive interventions out of hits."""
from .dashboard import count,source

TASKS = ("itransformer","dkd","simvp","tdgnn")
ACTIONS = ("half","stop","small")


def need(ok):
    if not ok:
        raise ValueError("梯度复查的分组、待核与有效样本数不一致")


def trace(a,n):
    need(count(a["n"],n)==n and not a.get("inactive"))
    before,after=[a[k] for k in ("before","after")]
    for p in (before,after):
        need(count(p["n"],n)==n and sum(count(p.get(k,0),n) for k in
             ("failed","passed","inconclusive"))==n)
        need(count(p["correct"],n)+count(p["wrong_tensor"],n)<=p.get("failed",0))
    extra=a["extra"]
    need(count(extra["exact"],n)<=extra.get("failed",0) and
         sum(count(extra.get(k,0),n) for k in ("quiet","failed","inconclusive"))==n)
    return dict(n=n,old=before["correct"],new=after["correct"],old_hold=before.get("inconclusive",0),
                pending=after.get("inconclusive",0),old_pass=before.get("passed",0),missed=after.get("passed",0),
                exact=extra["exact"],calls=count(extra["measured_calls"],50000))


def extra(a,n):
    need(count(a["n"],n)==n and len(set(a["inactive"]))==len(a["inactive"]))
    for j in a["inactive"]+a["changes"]:
        count(j,95)
    size=n-len(a["inactive"])
    before,after=[a[k] for k in ("before","after")]
    for r in (before,after):
        need(sum(count(r[k],size) for k in ("failed","quiet","inconclusive"))==size
             and count(r["exact"],size)+count(r["wrong"],size)==r["failed"])
    need(after["failed"]-before["failed"]==len(a["changes"]) and after["quiet"]==before["quiet"])
    return dict(n=size,inactive=n-size,old=before["exact"],new=after["exact"],
                wrong=after["wrong"],pending=after["inconclusive"],quiet=after["quiet"],
                calls=count(a["calls"],50000))


def check_rows(total,rows):
    for k in total:
        need(total[k]==sum(r[k] for r in rows))


def clean(doc,n):
    r=doc["control"]
    need(count(r["n"],n)==n and not r.get("inactive"))
    for side in ("before","after"):
        p=r[side]
        need(count(p["n"],n)==n and sum(count(p.get(k,0),n) for k in
             ("failed","inconclusive","passed"))==n and p.get("passed",0)==p["correct"])
    return count(r["after"].get("passed",0),n)


def summary(base):
    study=source(base,"transfer/retrace-fresh-summary.json")
    if study is None:
        return None
    total=trace(study["all"]["fault"],48)
    models={key:trace(study[key]["fault"],12) for key in TASKS}
    changes={key:trace(study[key]["fault"],16) for key in ACTIONS}
    for group in (models,changes):
        check_rows(total,group.values())
    control=clean(study["all"],32)
    need(control==sum(clean(study[k],8) for k in TASKS)
         ==sum(clean(study[k],16) for k in ("unchanged","genuine")))
    update=source(base,"transfer/midpoint-new-summary.json")
    midpoint=None
    if update:
        group=extra(update["all"]["fault"],72)
        rows={k:extra(update[k]["fault"],18) for k in TASKS}
        check_rows(group,rows.values())
        check_rows(group,[extra(update[k]["fault"],24) for k in ACTIONS])
        valid=extra(update["all"]["control"],24)
        need(valid["inactive"]==0)
        midpoint=dict(total=group,rows=rows,clean=valid["quiet"])
    return dict(total=total,rows=models,actions=changes,clean=control,midpoint=midpoint)
