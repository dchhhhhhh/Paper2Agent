"""Counterfactual evaluation of P0 versus augmented decisions on identical evidence."""
import argparse
from pathlib import Path
from collections import Counter

from paperflow.catalog import read, PROFILES
from paperflow.store import Job, signature
from paperflow.training import save
from paperflow.generation import publish, repair, PARTS
from paperflow.reading import input_check, analyze
from paperflow.validation import measure, permit, decide
from run_experiment import exclusive_run
from .cases import cases


def stage(key, root):
    path=root/("base-"+key)
    job=Job(path) if path.exists() else Job.create(root,key,name=path.name)
    if not input_check(job) or not analyze(job):
        raise ValueError("Need local data and reviewed spec")
    return job


def checked(job, revision):
    file=f"r{revision}.checks.json"
    job.state["revision"]=revision
    if job.has(file):
        return job.get(file)
    evidence=measure(job)
    job.put(file,evidence)
    job.flush()
    return evidence


def run_case(parent,graph,root,protocol=1):
    name="case-"+signature(graph)[:18]
    path=root/name
    if path.exists():
        j=Job(path)
    else:
        j=Job.create(root,parent.profile.key,name=name)
    if not j.has("r0.source.json"):
        j.put("inputs.json",parent.get("inputs.json"))
        j.put("spec.json",parent.get("spec.json"))
        publish(j,graph,0,PARTS[parent.profile.key],origin="paired_study",protocol=protocol)
    if j.get("r0.json")!=graph or j.get("r0.source.json")["gradient_protocol"]!=protocol:
        raise ValueError("Graph identity collision")
    row=checked(j,0)
    legacy=decide(j.profile,row["checks"],row["control"])
    new=row["decision"]
    report=dict(graph=signature(graph),model=j.token("r0.py"),old=legacy["decision"],new=new,
                old_parts=legacy["confirmed"],new_parts=row["confirmed"],repairs=[],
                proof=row["gradient_check"], trials=row["gradients"],
                independent={v["check"]:v["status"] for v in row["checks"]},
                control={v["check"]:v["status"] for v in row["control"]["checks"]})
    if protocol==2:
        report["path_patch"]=row.get("path_patch")
        report["protocol"]=protocol
    for i in (1,2):
        if row["decision"]!="repair":
            break
        if not j.has(f"r{i}.source.json"):
            repair(j,row)
        row=checked(j,i)
        parts=j.get(f"r{i}.source.json")["parts"]
        changed={part for part,v in j.get(f"r{i}.json").items() if v!=j.get(f"r{i-1}.json")[part]}
        report["repairs"].append(dict(parts=parts,changed=sorted(changed),decision=row["decision"],
                                      model=j.token(f"r{i}.py"),gradient=row["gradient_check"]["status"]))
        if protocol==2:
            patch=j.get(f"r{i}.source.json")
            report["repairs"][-1].update(origin=patch["origin"],graph=signature(j.get(f"r{i}.json")))
    report["final"]=row["decision"]
    if row["decision"]=="pass":
        j.put("permit.json",permit(j))
        j.flush()
        report["approved"]=j.token("permit.json")
    return report


def evaluate(root,protocol=1):
    with exclusive_run(root):
        result=[]
        for key,profile in PROFILES.items():
            parent=stage(key,root)
            for case in cases(profile):
                observations=run_case(parent,case.programs,root,protocol)
                record=dict(profile=key,key=case.key,family=case.family,target=case.target,**observations)
                result.append(record)
                save(root/"evaluation.json",result)
                print(len(result),key,case.key,observations["old"],observations["new"],observations["final"],flush=True)
        print(Counter((r["family"],r["old"],r["new"],r["final"]) for r in result))


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out",required=True,type=Path)
    parser.add_argument("--protocol",type=int,choices=(1,2),default=1)
    args=parser.parse_args()
    evaluate(args.out,args.protocol)
