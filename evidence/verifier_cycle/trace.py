"""Rebuild model requests locally or audit archived code and patches without a model."""
import argparse
import json
from pathlib import Path
from .produce import (BLIND, LOGS, HERE, PANELS, PREFIX, TASKS, apply_edits, code_path,
                      digest, folder, materialize, prior, prompt, read_json, save, sha)
from .assess import check_seal
from .panels import accepted, checked


def programs():
    selection=check_seal()
    verify_commitments()
    for task in TASKS:
        for key in selection[task]["pool"]:
            yield task,key,0,False
        for key in PANELS:
            n,_=accepted(task,key)
            for i in range(n+1):
                yield task,key,i,False
                yield task,key,i,True


def verify_commitments():
    original=read_json(HERE/"blind_commitments.json")
    measured={f"{t}/{k}":dict(file=digest(code_path(t,k)),record=digest(folder(t,k)/"freeze.json"))
              for t in TASKS for k in BLIND}
    if original!=measured:
        raise ValueError("Initial holdout source or generation record was replaced")
    return len(measured)


def lookup(task,key,n,review):
    return folder(task,key,n)/("judge.json" if review else "freeze.json")


def audit(logs):
    sessions=set()
    seen=set()
    calls=[]
    for task,key,n,review in programs():
        d=folder(task,key,n)
        stage,text,schema,before=prompt(task,key,n,review)
        goal=read_json(lookup(task,key,n,review))
        if (task,key,n,stage)!=(goal["task"],goal["key"],goal["version"],goal["stage"]):
            raise ValueError("Mismatched generation")
        files=sorted((logs/task/key/str(n)).glob(stage+"-*/call.json"),
                     key=lambda f:read_json(f)["started_utc"])
        fmt=0
        complete=False
        for p in files:
            if p in seen or complete:
                raise ValueError(f"Unexpected extra attempt {p.parent.name}")
            seen.add(p)
            meta=read_json(p)
            message=(p.parent/"prompt.txt").read_text(encoding="utf8")
            if (message!=PREFIX+text or meta["stage"]!=stage or
                    read_json(p.parent/"output-schema.json")!=schema):
                raise ValueError(f"Different inputs {p.parent.name}")
            info=dict(task=task,key=key,version=n,stage=stage,prompt_sha256=sha(text),
                      **{f:meta[f] for f in ("attempt_id","provider","requested_model",
                                              "started_utc","finished_utc","usage")})
            calls.append(info)
            if meta["status"]=="failed":
                info["outcome"]="call_error"
                continue
            if meta["status"]!="completed" or meta["thread_id"] in sessions:
                raise ValueError("Missing completion or non-independent session")
            sessions.add(meta["thread_id"])
            raw=(p.parent/"response.txt").read_text(encoding="utf8")
            info["response_sha256"]=sha(raw)
            if (d/f"{stage}{fmt}.json").exists():
                failure=read_json(d/f"{stage}{fmt}.json")
                for k in ("response_sha256","prompt_sha256","stage"):
                    if info[k]!=failure[k]:
                        raise ValueError("Missing unusable response")
                try:
                    materialize(stage,json.loads(raw),before)
                except (ValueError,SyntaxError,IndexError,KeyError):
                    pass
                else:
                    raise ValueError("Dropped a valid response")
                info["outcome"]="unusable_reply"
                problem=failure["issue"]
                text+="\nPrevious reply could not be applied: "+problem+". Correct formatting, preserve the same scientific task.\n"
                fmt+=1
                continue
            obj=json.loads(raw)
            code=materialize(stage,obj,before)
            if code is not None:
                output=checked(task,key,n)
                info["artifact_sha256"]=sha(code)
                if output.read_bytes()!=code.encode() or goal["artifact_sha256"]!=sha(code):
                    raise ValueError("Changed generated code")
                if before is not None and sha(before)!=goal["prior_sha256"]:
                    raise ValueError("Wrong parent")
                obj.pop("python",None)
            if obj!=goal["reply"] or goal["prompt_sha256"]!=sha(text) or goal["response_sha256"]!=sha(raw):
                raise ValueError("Unexpected response or call")
            info["outcome"]="recorded"
            complete=True
        if not complete:
            raise ValueError((task,key,n,stage,"incomplete"))
    if set(logs.rglob("call.json"))!=seen:
        raise ValueError("Unreported call attempt")
    return sorted(calls,key=lambda r:r["started_utc"])


def verify_archived():
    """A fresh checkout has no private prompts or original paper text."""
    checks={}
    for task in TASKS:
        for rep in ("r1","r2","r3"):
            src=prior(task,rep)
            checks[sha(src)]=src
    stored=read_json(HERE/"calls.json")
    completed=[r for r in stored if r["outcome"]=="recorded"]
    calls={(r["task"],r["key"],r["version"],r["stage"]):r for r in completed}
    if len(completed)!=len(calls):
        raise ValueError("Extra recorded program")
    for t,k,n,rev in programs():
        m=read_json(lookup(t,k,n,rev))
        row=calls.pop((t,k,n,m["stage"]))
        if not all(m[field]==row[field] for field in ("prompt_sha256","response_sha256")):
            raise ValueError("Call mismatch")
        if rev:
            continue
        code=checked(t,k,n).read_text(encoding="utf8")
        if k not in PANELS and apply_edits(checks[m["prior_sha256"]],m["reply"]["edits"])!=code:
            raise ValueError("Patches do not reproduce the stored source")
        if sha(code)!=row["artifact_sha256"]:
            raise ValueError("Code mismatch")
        checks[sha(code)]=code
    if calls:
        raise ValueError("Unaccounted records")
    return len(completed)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--logs",type=Path,default=LOGS)
    parser.add_argument("--out",type=Path,required=True)
    options=parser.parse_args()
    result=audit(options.logs)
    save(options.out,result)
    print("Verified",len(result),"attempts and",sum(x["outcome"]=="recorded" for x in result),"artifacts")
