"""Replay archived programs without model calls, training data or executing a generated script as CLI."""
import argparse
from pathlib import Path

from .generate import TASKS, HERE, save, digest
from .experiment import RUN, collect, rows, location, schedule
from .results import compare, seal, check_seal, summarize


def replay(output,jobs=2,full=False):
    decision=check_seal()
    phases=["candidates","history","fresh","confirm"] if full else ["fresh","confirm"]
    root=output.resolve()
    if root.is_relative_to(HERE):
        raise ValueError("Use a separate output directory outside the archive")
    root.mkdir(parents=True,exist_ok=False)
    records={}
    for phase in phases:
        target=root/("confirm" if phase=="confirm" else "run")
        prior=HERE/"confirm" if phase=="confirm" else RUN
        if phase=="history" and schedule(phase,TASKS,target)!=schedule(phase,TASKS,prior):
            raise ValueError("Different ranking. Inspect the repeated development observations.")
        collect(target,phase,jobs,TASKS)
        for t,s,k in schedule(phase,TASKS,prior):
            old=location(prior,t,s,k)
            new=location(target,t,s,k)
            item=compare(rows(prior,t,s,k),rows(target,t,s,k))
            records["/".join((phase,t,s,k))]=dict(**item,same_bytes=digest(old)==digest(new))
        if phase=="history" and seal(target)!=decision:
            raise ValueError("Replay changes frozen selection inputs. Inspect historical files.")
    data=summarize(root/"run",root/"confirm")
    summary=dict(records=records,observations=sum(v["rows"] for v in records.values()),
                 identical_files=sum(v["same_bytes"] for v in records.values()),
                 files=len(records),changed_status=sum(len(v["changed_decisions"]) for v in records.values()),
                 changed_details=sum(len(v["changed_details"]) for v in records.values()),
                 same_summary=data==summarize())
    save(root/"comparison.json",summary)
    print({k:v for k,v in summary.items() if k!="records"})
    if not summary["same_summary"] or summary["changed_status"] or summary["changed_details"]:
        raise ValueError("Recorded outcomes differ, inspect comparison.json")
    return summary


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output",type=Path)
    parser.add_argument("--jobs",type=int,choices=range(1,5),default=2)
    parser.add_argument("--full",action="store_true")
    options=parser.parse_args()
    replay(options.output,options.jobs,options.full)
