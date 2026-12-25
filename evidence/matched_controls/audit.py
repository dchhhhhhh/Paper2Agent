"""Check generation, scoring, preservation and final confirmation. No service is needed to verify."""
import argparse
import json

from .generate import (HERE, LOGS, TASKS, PANELS, ARMS, programs, prompt, origin, folder, code,
                       past, digest, save, sha, read_json)
from .experiment import accepted, approved, RUN
from .results import summarize
from evidence.retained_checks.audit import verify as verify_prior
from verification_cycle import apply_edits


def requests():
    for t in TASKS:
        for key in programs(t)[1:]:
            yield t,key,False
        last=accepted(t)[0]
        for key in PANELS:
            yield t,key,False
            yield t,key,True
            if key==last:
                break


def record(t,key,judge):
    return read_json(folder(t,key)/("judge.json" if judge else "freeze.json"))


def trace():
    entries=[]
    seen=set()
    calls=set()
    for t,k,judge in requests():
        stage,text,schema,parent=prompt(t,k,judge)
        spec=record(t,k,judge)
        done=False
        invalid=0
        files=sorted((LOGS/t/k).glob(stage+"-*/call.json"), key=lambda f: read_json(f)["started_utc"])
        for file in files:
            c=read_json(file)
            raw=(file.parent/"prompt.txt").read_text(encoding="utf8")
            if (done or file in calls or c["stage"]!=stage or raw!=past.PREFIX+text
                or read_json(file.parent/"output-schema.json")!=schema):
                raise ValueError("Unexplained model attempt")
            calls.add(file)
            meta=dict(task=t,id=k,stage=stage,prompt_sha256=sha(text))
            meta.update({a:c[a] for a in ("attempt_id","status","started_utc","finished_utc",
                                           "provider","requested_model","usage")})
            entries.append(meta)
            if c["status"]=="failed":
                continue
            if c["status"]!="completed" or not c.get("thread_id") or c["thread_id"] in seen:
                raise ValueError("Missing new model session")
            seen.add(c["thread_id"])
            response=(file.parent/"response.txt").read_text(encoding="utf8")
            meta["response_sha256"]=sha(response)
            try:
                obj=json.loads(response)
                program=past.materialize(stage,obj,parent)
            except (KeyError,ValueError,TypeError,SyntaxError,IndexError) as exc:
                meta["status"]="invalid"
                previously=read_json(folder(t,k)/f"{stage}_invalid{invalid}.json")
                if previously["issue"]!=past.normalize_issue(exc) or any(
                        meta[f]!=v for f,v in previously.items() if f!="issue"):
                    raise ValueError("Invalid attempt drift")
                invalid+=1
                continue
            if program is not None:
                if program.encode()!=approved(t,k).read_bytes():
                    raise ValueError("Program changed")
                meta["artifact_sha256"]=sha(program)
                obj.pop("python",None)
            if spec["reply"]!=obj or any(meta.get(f)!=spec.get(f) for f in (
                    "task","id","stage","prompt_sha256","response_sha256","artifact_sha256")):
                raise ValueError("Model reply differs from program or receipt")
            done=True
        if not done:
            raise ValueError("Missing response")
    if calls!=set(LOGS.rglob("call.json")):
        raise ValueError("Missing attempt")
    return sorted(entries,key=lambda x:x["started_utc"])


def inventory():
    fixed=["PROTOCOL.md","generate.py","experiment.py","results.py","audit.py","commitment.json",
           "sealed.json","calls.json","summary.json"]
    files=[HERE/name for name in fixed]
    for d in (RUN,HERE/"products",HERE/"confirm"):
        files.extend(x for x in d.rglob("*") if x.suffix in (".py",".json"))
    return {p.relative_to(HERE).as_posix():digest(p) for p in sorted(files)}


def verify():
    verify_prior()
    if inventory()!=read_json(HERE/"records.json"):
        raise ValueError("Different files")
    calls=read_json(HERE/"calls.json")
    completed=[r for r in calls if r["status"]=="completed"]
    indexed={(c["task"],c["id"],c["stage"]):c for c in completed}
    if len(indexed)!=len(completed):
        raise ValueError("Repeated output")
    for t,key,judge in requests():
        receipt=record(t,key,judge)
        meta=indexed.pop((t,key,receipt["stage"]))
        if any(receipt.get(k)!=meta.get(k) for k in (
                     "task","id","stage","prompt_sha256","response_sha256","artifact_sha256")):
            raise ValueError("Generation changed")
        if not judge and receipt["artifact_sha256"]!=digest(approved(t,key)):
            raise ValueError("Unexpected output")
        if key in ARMS:
            old=origin(t)[1].read_text(encoding="utf8")
            if (receipt["prior_sha256"]!=sha(old) or
                apply_edits(old,receipt["reply"]["edits"]).encode()!=code(t,key).read_bytes()):
                raise ValueError("Patch drift")
    for task in TASKS:
        attempts=programs(task)[1:]
        if attempts and len({record(task,k,False)["prompt_sha256"] for k in attempts})!=1:
            raise ValueError("Inputs were not matched")
    if indexed or summarize()!=read_json(HERE/"summary.json"):
        raise ValueError("Inconsistent evaluation")
    # Keep repeated executions as evidence even when their verdicts disagree.
    for task in TASKS:
        decision=read_json(HERE/"sealed.json")["selection"][task]
        if decision["candidate"] not in (decision["development"]["first"],"old"):
            raise ValueError("A different candidate appeared after ranking")
        generated=set(p.name for p in (HERE/"products"/task).iterdir() if p.is_dir())
        if generated!={k for t,k,_ in requests() if t==task}:
            raise ValueError("Unexpected model artifacts")
    return len(completed)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--record", action="store_true")
    o=p.parse_args()
    if o.record:
        save(HERE/"calls.json",trace())
        save(HERE/"records.json",inventory())
    print("Verified",verify(),"completed model outputs, prior evidence and confirmation")
