"""Compare selected executions against declared controls. This cannot supply a new verdict."""
import argparse
from collections import Counter

from evidence.matched_controls.generate import PARENTS, TASKS
from verification_planner import digest, read_json, save
from verification_differences import compare_returns
from . import run, links

HERE=run.HERE


def analyze(t):
    counts=run.check(t)
    source=HERE/(t+".json")
    data=read_json(source)
    out=dict(coverage=counts,diagnostic=digest(source))
    if not counts["events"]:
        out.update(backlinks=links.verify(t),fallback=digest(HERE/(t+"_links.json")))
        return out
    pairs={}
    for k,r in data["records"].items():
        if k=="base":
            continue
        parent=PARENTS.get(k,"base")
        ref=data["records"][parent]
        if not (r["same"] and ref["same"]):
            pairs[k]=dict(control=parent,excluded=True)
            continue
        info=compare_returns(ref["trace"],r["trace"])
        pairs[k]=dict(control=parent,**info)
    out.update(pairs=pairs)
    return out


def build():
    code=[run.OBSERVER,links.OBSERVER,run.ROOT/"verification_differences.py",HERE/"run.py",
          HERE/"links.py",HERE/"summary.py",HERE/"SCOPE.md"]
    return dict(sources={p.relative_to(run.ROOT).as_posix():digest(p) for p in code},
                measurements={t:analyze(t) for t in TASKS})


def verify():
    stats=build()
    if stats!=read_json(HERE/"summary.json"):
        raise ValueError("Diagnostics or summary changed")
    return stats


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--write",action="store_true")
    if p.parse_args().write:
        save(HERE/"summary.json",build())
    for task,info in verify()["measurements"].items():
        print(task,info["coverage"],info.get("backlinks"))
        for k,pair in info.get("pairs",{}).items():
            print(k,pair["control"],dict(Counter(s["kind"] for s in pair.get("signals",[]))))
