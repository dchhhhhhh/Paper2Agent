"""Add an automatically positioned trace to the same independently calibrated repair prompt."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path

from evidence.observation_repair import generate as earlier
from evidence.verifier_cycle.produce import WORK, materialize, normalize_issue, PREFIX
from verification_planner import read_json, save, digest, invoke_model
from verification_cycle import encode, sha, apply_edits
from observation_feedback import measured_contrasts

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
LOGS=WORK/"automatic_feedback_calls"
ARMS=("c1","c2","c3")
TRACE=ROOT/"evidence"/"auto_observation"/"run"/"questions-holdout-original.json"
EXPLAIN="""Additional measured comparisons selected automatically, using only the
two preceding runs, in the same order. The tracer searched pairs of tensors returned
by verifier functions and looked for their values in record columns of matching shape.
For a location with uniquely equal values in the first run, the second run differed.
If listed, matches are the row indices equal in value to each of the returned tensors,
and left and right are max absolute differences to them. Integer metadata are included
as found. Row indices are execution-local and cannot be used in code. Value identity
alone does not prove data dependency. This diagnostic does not decide which value
is appropriate. Use the original computation and contract to investigate.
"""


def locate():
    data=read_json(TRACE)
    k="questions-holdout-original"
    recorded=read_json(TRACE.parents[1]/"summary.json")["blocks"][k]["record_sha256"]
    if (digest(TRACE)!=recorded or data["program"]!=sha(earlier.parent()) or
            data["observer"]!=digest(ROOT/"verification_observer.py")):
        raise ValueError("Different source")
    a,b=[data["rows"][key] for key in earlier.POSITIVE]
    if not a["same_result"] or not b["same_result"]:
        raise ValueError("Instrumentation changed observations")
    return measured_contrasts(a["trace"],b["trace"])


def plan():
    files=[TRACE, HERE/"PROTOCOL.md", HERE/"generate.py", HERE/"feedback.json",
           ROOT/"verification_observer.py", ROOT/"observation_feedback.py",
           earlier.HERE/"records.json", earlier.HERE/"sealed.json"]
    return {p.relative_to(ROOT).as_posix():digest(p) for p in files}


def build():
    data=locate()
    if read_json(HERE/"feedback.json")!=data or read_json(HERE/"plan.json")!=plan():
        raise ValueError("Prompt construction or measured evidence changed")
    stage,control,schema,src=earlier.prompt(earlier.CONTROL[0])
    delimiter="\nPREVIOUS PROGRAM\n"
    if control.count(delimiter)!=1:
        raise ValueError("Ambiguous prompt")
    note="\n"+EXPLAIN+encode(data)
    request=control.replace(delimiter,note+delimiter)
    ref=read_json(earlier.place(earlier.CONTROL[0])/"freeze.json")
    if sha(control)!=ref["prompt_sha256"] or request.replace(note,"")!=control:
        raise ValueError("Apart from the measured contrast, the inputs must be identical")
    return stage,request,schema,src


def folder(key):
    if key not in ARMS:
        raise ValueError("Unknown repair")
    return HERE/"products"/key


def create(key,task):
    stage,text,schema,prev=task
    d=folder(key)
    d.mkdir(exist_ok=True,parents=True)
    if (d/"freeze.json").exists():
        return
    for i in range(3):
        rejected=d/f"invalid{i}.json"
        if rejected.exists():
            continue
        raw=invoke_model(stage=stage,prompt=text,schema=schema,log_dir=LOGS/key,timeout=2400)
        meta=dict(id=key,stage=stage,prompt_sha256=sha(text),response_sha256=sha(raw))
        try:
            reply=json.loads(raw)
            src=materialize(stage,reply,prev)
        except (ValueError,TypeError,IndexError,KeyError,SyntaxError) as ex:
            save(rejected,dict(**meta,issue=normalize_issue(ex)))
            continue
        with (d/"verifier.py").open("xb") as file:
            file.write(src.encode())
        save(d/"freeze.json",dict(**meta,prior_sha256=sha(prev),artifact_sha256=sha(src),reply=reply))
        print(key,sha(src),flush=True)
        return
    raise ValueError("Invalid code responses")


def audit():
    stage,text,schema,prev=build()
    sessions=set()
    calls=[]
    for key in ARMS:
        done=False
        invalid=0
        paths=sorted((LOGS/key).glob(stage+"-*/call.json"),key=lambda p:read_json(p)["started_utc"])
        for file in paths:
            c=read_json(file)
            if (done or c["stage"]!=stage or read_json(file.parent/"output-schema.json")!=schema or
                    (file.parent/"prompt.txt").read_text(encoding="utf8")!=PREFIX+text):
                raise ValueError("Different model inputs")
            data=dict(id=key,stage=stage,prompt_sha256=sha(text))
            data.update({k:c[k] for k in ("attempt_id","started_utc","finished_utc","status","usage")})
            calls.append(data)
            if c["status"]=="failed":
                continue
            if c["status"]!="completed" or not c.get("thread_id") or c["thread_id"] in sessions:
                raise ValueError("Unexpected model session")
            sessions.add(c["thread_id"])
            raw=(file.parent/"response.txt").read_text(encoding="utf8")
            data["response_sha256"]=sha(raw)
            try:
                reply=json.loads(raw)
                code=materialize(stage,reply,prev)
            except (ValueError,TypeError,IndexError,KeyError,SyntaxError) as ex:
                data["status"]="invalid"
                saved=read_json(folder(key)/f"invalid{invalid}.json")
                if saved["issue"]!=normalize_issue(ex) or any(data[k]!=saved[k] for k in saved if k!="issue"):
                    raise ValueError("Unreported issue")
                invalid+=1
                continue
            fixed=read_json(folder(key)/"freeze.json")
            data["artifact_sha256"]=sha(code)
            if (reply!=fixed["reply"] or code.encode()!=(folder(key)/"verifier.py").read_bytes()
                or any(data[k]!=fixed[k] for k in ("id","stage","prompt_sha256","response_sha256","artifact_sha256"))):
                raise ValueError("Modified response")
            done=True
        if not done:
            raise ValueError("Incomplete response")
    if len(calls)!=len(list(LOGS.rglob("call.json"))):
        raise ValueError("Unreported attempt")
    return sorted(calls,key=lambda d:d["started_utc"])


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("phase",choices=("plan","generate","trace"))
    opts=p.parse_args()
    if opts.phase=="plan":
        notes=locate()
        save(HERE/"feedback.json",notes)
        save(HERE/"plan.json",plan())
        print(len(notes["observations"]),"automatically selected comparisons",sha(build()[1]))
    elif opts.phase=="generate":
        task=build()
        with ThreadPoolExecutor(max_workers=3) as pool:
            jobs=[pool.submit(create,k,task) for k in ARMS]
            for job in jobs:
                job.result()
    else:
        save(HERE/"calls.json",audit())
