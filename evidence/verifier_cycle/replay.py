"""Replay selected or all frozen arms, including the independent panel witnesses."""
import argparse
from pathlib import Path
from .assess import check_seal, rows
from .panels import accepted, checked
from .produce import (TASKS, STUDY, PANELS, BASELINE, BLIND, digest, folder, read_json, save, HERE)
from .run import execute, isolated, panel, result_path
from .report import summarize, inventory, matrix
from .consensus import compute
from .trace import verify_archived
from verifier_quality import evaluate


def archive():
    if inventory()!=read_json(HERE/"records.json"):
        raise ValueError("Changed records or unexpected products")
    result=summarize()
    if result!=read_json(HERE/"summary.json") or matrix(result)!=(HERE/"MATRIX.md").read_text(encoding="utf8"):
        raise ValueError("Recorded score differs from recomputation")
    if compute(result)!=read_json(HERE/"votes.json"):
        raise ValueError("Secondary disagreement diagnostic changed")
    return verify_archived()


def replay(out,jobs,all_programs=False,task=None):
    count=archive()
    selections=check_seal()
    out.mkdir(exist_ok=False,parents=True)
    report={"recorded_calls":count,"all_programs":all_programs,"observations":0,
            "by_task":{},"differences":[],"detail_differences":[],"witness_differences":[]}
    for name in ([task] if task else TASKS):
        pick=selections[name]
        report["by_task"][name]={"observations":0,"witness_panels":0}
        for stage in PANELS:
            n,_=accepted(name,stage)
            original=read_json(folder(name,stage,n)/"quality.json")["evidence"]
            fresh=isolated(["witness",name,stage,n,digest(checked(name,stage,n))])
            save(out/f"{name}_{stage}_witness.json",fresh)
            report["by_task"][name]["witness_panels"]+=1
            if original!=fresh:
                report["witness_differences"].append([name,stage])
        arms=[*BASELINE,*pick["pool"]] if all_programs else [pick["candidate"]]
        execute(name,(*STUDY,*BLIND),arms,jobs,root=out)
        for stage in (*STUDY,*BLIND):
            cases=panel(name,stage)[0]
            for arm in arms:
                if arm in BASELINE and stage not in PANELS:
                    continue
                original=rows(name,stage,arm)
                fresh=read_json(result_path(name,stage,arm,root=out))["rows"]
                a,b=[evaluate(cases,r) for r in (original,fresh)]
                for key in cases:
                    report["observations"]+=1
                    report["by_task"][name]["observations"]+=1
                    def signature(stats,data):
                        return [stats["status"][key],stats["paired"].get(key),data[key].get("error")]
                    old=signature(a,original)
                    new=signature(b,fresh)
                    if old!=new:
                        report["differences"].append(dict(task=name,stage=stage,arm=arm,key=key,
                                                          original=old,repeated=new))
                    if original[key]!=fresh[key]:
                        report["detail_differences"].append([name,stage,arm,key])
    save(out/"comparison.json",report)
    print("Replayed",report["observations"],"observations.",
          len(report["differences"]),"decision differences,",
          len(report["detail_differences"]),"individual record differences,",
          len(report["witness_differences"]),"witness differences")
    return not (report["differences"] or report["witness_differences"])


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--out",type=Path)
    p.add_argument("--task",choices=TASKS)
    p.add_argument("--jobs",type=int,choices=range(1,7),default=4)
    p.add_argument("--all-programs",action="store_true")
    args=p.parse_args()
    if args.out is None:
        print("Verified study, decisions, generated edits and",archive(),"model outputs.")
    else:
        raise SystemExit(0 if replay(**vars(args)) else 1)
