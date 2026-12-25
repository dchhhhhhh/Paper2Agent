"""Check source citations and rebuild the archived requests when the local cache is available."""
import argparse
import json
from .generate import (HERE, ROUNDS, MODES, LOGS, SCHEMA, sha, request, path_for)
from .measure import source, summarize
from evidence.verification_upgrade.provenance import PREFIX
from verification_planner import digest, read_json, save


def trace():
    records=[]
    sessions=set()
    for m in MODES:
        body=request(m)
        for r in ROUNDS:
            base=path_for(m,r)
            calls=sorted((LOGS/m/r).glob("*/call.json"),key=lambda p:read_json(p)["started_utc"])
            completed=False
            index=0
            for f in calls:
                raw=read_json(f)
                if completed or raw["stage"]!="scope":
                    raise ValueError("Extra attempt")
                if (f.parent/"prompt.txt").read_text(encoding="utf8")!=PREFIX+body:
                    raise ValueError("Unexpected prompt")
                if read_json(f.parent/"output-schema.json")!=SCHEMA:
                    raise ValueError("Unexpected schema")
                row={key:raw[key] for key in ("attempt_id","status","usage","started_utc","finished_utc")}
                row.update(mode=m,rep=r,prompt_sha256=sha(body))
                records.append(row)
                if raw["status"]=="failed":
                    continue
                if raw["status"]!="completed" or raw["thread_id"] in sessions:
                    raise ValueError("Non-independent session")
                sessions.add(raw["thread_id"])
                reply=(f.parent/"response.txt").read_text(encoding="utf8")
                obj=json.loads(reply)
                code=obj.pop("python").strip()+"\n"
                row.update(artifact_sha256=sha(code),response_sha256=sha(reply))
                path=base/f"syntax{index}.json"
                if path.exists():
                    row["status"]="syntax_error"
                    index+=1
                else:
                    path=base/"freeze.json"
                    if source(m,r).read_bytes()!=code.encode():
                        raise ValueError("Unarchived code")
                    completed=True
                if read_json(path)!=dict(mode=m,rep=r,prompt_sha256=sha(body),
                    artifact_sha256=sha(code),response_sha256=sha(reply),explanation=obj):
                    raise ValueError("Metadata mismatch")
            if not completed:
                raise ValueError("Missing program")
    if len(records)!=len(list(LOGS.rglob("call.json"))):
        raise ValueError("Untracked attempts")
    return records


def inventory():
    paths=[HERE/n for n in ("generate.py","PROTOCOL.md","scope.json","measure.py","calls.json")]
    paths+=[p for n in ("run","generated") for p in (HERE/n).rglob("*") if p.suffix in (".py",".json")]
    return {p.relative_to(HERE).as_posix():digest(p) for p in sorted(paths)}


def verify():
    if read_json(HERE/"records.json")!=inventory():
        raise ValueError("Archive drift")
    calls=[c for c in read_json(HERE/"calls.json") if c["status"]=="completed"]
    if len(calls)!=len(MODES)*len(ROUNDS):
        raise ValueError("Incomplete calls")
    if {(c["mode"],c["rep"]) for c in calls}!={(m,r) for m in MODES for r in ROUNDS}:
        raise ValueError("Mismatched assignments")
    for c in calls:
        m,r=c["mode"],c["rep"]
        meta=read_json(path_for(m,r)/"freeze.json")
        if any(c[k]!=meta[k] for k in ("prompt_sha256","response_sha256","artifact_sha256")):
            raise ValueError("Generated record mismatch")
    if summarize()!=read_json(HERE/"run/summary.json"):
        raise ValueError("Decision mismatch")
    return len(calls)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--record",action="store_true")
    opt=p.parse_args()
    if opt.record:
        save(HERE/"calls.json",trace())
        save(HERE/"records.json",inventory())
    print("Verified",verify(),"independent programs and all scoped results")
