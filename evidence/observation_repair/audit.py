"""Rebuild exact requests locally, then check the shareable records offline."""
import argparse
import json
from .generate import (ARMS, CONTROL, TRACED, PANELS, HERE, LOGS, digest, read_json, save, sha,
        prompt, place, materialize, normalize_issue, parent)
from .run import sealed, accepted, approved
from .report import summarize
from evidence.verification_upgrade.provenance import PREFIX
from evidence.auto_scope.audit import verify as original
from verification_cycle import apply_edits


def targets():
    for key in ARMS:
        yield key,False
    last=accepted()[0]
    for key in PANELS:
        yield key,False
        yield key,True
        if key==last:
            return


def record(key,judge):
    return read_json(place(key)/("judge.json" if judge else "freeze.json"))


def trace():
    seen=set()
    attempts=[]
    for k,recheck in targets():
        stage,body,schema,before=prompt(k,recheck)
        f=record(k,recheck)
        files=sorted((LOGS/k).glob(stage+"-*/call.json"),key=lambda p:read_json(p)["started_utc"])
        done=False
        errors=0
        for file in files:
            call=read_json(file)
            if done or call["stage"]!=stage or (file.parent/"prompt.txt").read_text(encoding="utf8")!=PREFIX+body:
                raise ValueError("Unaccounted or inconsistent request")
            if read_json(file.parent/"output-schema.json")!=schema:
                raise ValueError("Changed schema")
            row=dict(id=k,stage=stage,prompt_sha256=sha(body))
            attempts.append(row)
            row.update({key:call[key] for key in ("attempt_id","started_utc","finished_utc","status","usage")})
            if call["status"]=="failed":
                continue
            if call["status"]!="completed" or call["thread_id"] in seen:
                raise ValueError("Expected a new complete session")
            seen.add(call["thread_id"])
            raw=(file.parent/"response.txt").read_text(encoding="utf8")
            row["response_sha256"]=sha(raw)
            try:
                data=json.loads(raw)
                code=materialize(stage,data,before)
            except (ValueError,KeyError,TypeError,IndexError,SyntaxError) as exc:
                row["status"]="invalid"
                dropped=read_json(place(k)/f"{stage}_invalid{errors}.json")
                if dropped["issue"]!=normalize_issue(exc) or any(row[v]!=dropped[v] for v in dropped if v!="issue"):
                    raise ValueError("Discarded reply drift")
                errors+=1
                continue
            if code is not None:
                if approved(k).read_bytes()!=code.encode():
                    raise ValueError("Incorrect source")
                row["artifact_sha256"]=sha(code)
                data.pop("python",None)
            if any(row.get(v)!=f.get(v) for v in ("id","stage","prompt_sha256","response_sha256","artifact_sha256")):
                raise ValueError("Generation mismatch")
            if f["reply"]!=data:
                raise ValueError("Altered response")
            done=True
        if not done:
            raise ValueError("Incomplete")
    if len(attempts)!=len(list(LOGS.rglob("call.json"))):
        raise ValueError("Unrecorded invocation")
    return sorted(attempts,key=lambda x:x["started_utc"])


def inventory():
    paths=[HERE/name for name in ("PROTOCOL.md","sealed.json","calls.json","summary.json","commitment.json",
                                  "generate.py","run.py","report.py")]
    paths+=[p for folder in ("products","run") for p in (HERE/folder).rglob("*") if p.suffix in (".py",".json")]
    return {p.relative_to(HERE).as_posix():digest(p) for p in sorted(paths)}


def verify():
    sealed()
    if read_json(HERE/"sealed.json")["products"]["panel0"]!=read_json(HERE/"commitment.json"):
        raise ValueError("Initial independent panel is inconsistent with commitment")
    original()
    if read_json(HERE/"records.json")!=inventory():
        raise ValueError("Records changed")
    calls=[r for r in read_json(HERE/"calls.json") if r["status"]=="completed"]
    ids={(r["id"],r["stage"]):r for r in calls}
    if len(ids)!=len(calls):
        raise ValueError("Repeated invocation")
    for group in (CONTROL,TRACED):
        if len({record(k,False)["prompt_sha256"] for k in group})!=1:
            raise ValueError("Inconsistent variants within arm")
    if record(CONTROL[0],False)["prompt_sha256"]==record(TRACED[0],False)["prompt_sha256"]:
        raise ValueError("Missing experimental contrast")
    origin=parent()
    for k,j in targets():
        f=record(k,j)
        c=ids.pop((k,f["stage"]))
        if not all(c.get(field)==f.get(field) for field in ("artifact_sha256","response_sha256","prompt_sha256")):
            raise ValueError("Call differs from artifact")
        if not j and digest(approved(k))!=f["artifact_sha256"]:
            raise ValueError("Wrong source")
        if k in ARMS and (f["prior_sha256"]!=sha(origin) or
            apply_edits(origin,f["reply"]["edits"]).encode()!=approved(k).read_bytes()):
            raise ValueError("Edited program differs from original output")
    if ids or summarize()!=read_json(HERE/"summary.json"):
        raise ValueError("Recomputation failure")
    return len(calls)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--record",action="store_true")
    opt=p.parse_args()
    if opt.record:
        save(HERE/"calls.json",trace())
        save(HERE/"records.json",inventory())
    print("Reconstructed",verify(),"outputs and scores")
