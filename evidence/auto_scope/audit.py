"""Check the held-out question selection inputs, authorship and recomputed scores."""
import argparse
from .generate import (HERE, ROUNDS, EXTRA, LOGS, SCOPE, GUIDE, KEYS, folder, sha, digest,
                       prompt, normalize, read_json, save, materials)
from .measure import approved, summarize
from . import breadth
from evidence.verification_upgrade.provenance import PREFIX
from evidence.reference_scope import audit as previous
from evidence.reference_scope.generate import request


def inventory():
    paths=[HERE/n for n in ("generate.py","measure.py","breadth.py","observe.py","observer.json",
                            "PROTOCOL.md","DIVERSITY.md","BREADTH.md","calls.json")]
    paths+=[p for n in ("run","generated","breadth") for p in (HERE/n).rglob("*") if p.suffix in (".py",".json")]
    return {p.relative_to(HERE).as_posix():digest(p) for p in sorted(paths)}


def trace():
    if GUIDE+materials(SCOPE["questions"])!=request("source"):
        raise ValueError("Different raw materials between experiments")
    sessions=set()
    for f in previous.LOGS.rglob("call.json"):
        m=read_json(f)
        if m["status"]=="completed":
            sessions.add(m["thread_id"])
    records=[]
    for r in (*ROUNDS,*EXTRA):
        for stage in ("discover","scope"):
            body,schema=prompt(r,stage)
            if any(q in body for q in SCOPE["questions"].values()):
                raise ValueError("A fixed diagnostic question was included in the input")
            files=sorted((LOGS/r).glob(stage+"-*/call.json"),key=lambda p:read_json(p)["started_utc"])
            complete=False
            j=0
            for p in files:
                raw=read_json(p)
                if complete or raw["stage"]!=stage:
                    raise ValueError("Unexpected attempt")
                if (p.parent/"prompt.txt").read_text(encoding="utf8")!=PREFIX+body:
                    raise ValueError("Unexpected prompt")
                if read_json(p.parent/"output-schema.json")!=schema:
                    raise ValueError("Unexpected schema")
                record={k:raw[k] for k in ("attempt_id","status","started_utc","finished_utc","usage")}
                record.update(stage=stage,rep=r,prompt_sha256=sha(body))
                records.append(record)
                if raw["status"]=="failed":
                    continue
                if raw["status"]!="completed" or raw["thread_id"] in sessions:
                    raise ValueError("Non-independent invocation")
                sessions.add(raw["thread_id"])
                reply=(p.parent/"response.txt").read_text(encoding="utf8")
                info=dict(rep=r,stage=stage,prompt_sha256=sha(body),response_sha256=sha(reply))
                record["response_sha256"]=sha(reply)
                try:
                    data,code=normalize(stage,reply)
                except (ValueError,KeyError,TypeError,SyntaxError) as ex:
                    if read_json(folder(r)/f"{stage}_invalid{j}.json")!=dict(**info,problem=str(ex)[:100]):
                        raise ValueError("Unrecorded invalid output")
                    record["status"]="invalid"
                    j+=1
                    continue
                if code is not None:
                    if approved(r).read_bytes()!=code.encode("utf8"):
                        raise ValueError("Different program")
                    record["artifact_sha256"]=info["artifact_sha256"]=sha(code)
                if read_json(folder(r)/(stage+".json"))!=dict(**info,reply=data):
                    raise ValueError("Output metadata mismatch")
                complete=True
            if not complete:
                raise ValueError("Incomplete attempt")
    if len(records)!=len(list(LOGS.rglob("call.json"))):
        raise ValueError("Unexpected invocation")
    return sorted(records,key=lambda r:r["started_utc"])


def verify():
    previous.verify()
    if inventory()!=read_json(HERE/"records.json"):
        raise ValueError("Archive changed")
    calls=[x for x in read_json(HERE/"calls.json") if x["status"]=="completed"]
    expected={(r,k) for r in (*ROUNDS,*EXTRA) for k in ("discover","scope")}
    if len(calls)!=len(expected) or {(x["rep"],x["stage"]) for x in calls}!=expected:
        raise ValueError("Missing records")
    for c in calls:
        d=read_json(folder(c["rep"])/(c["stage"]+".json"))
        if any(c.get(k)!=d.get(k) for k in ("stage","rep","prompt_sha256","response_sha256","artifact_sha256")):
            raise ValueError("Bad metadata")
        if c["stage"]=="discover" and set(d["reply"])!=set(KEYS):
            raise ValueError("Unexpected questions")
    prompts={r:read_json(folder(r)/"discover.json")["prompt_sha256"] for r in (*ROUNDS,*EXTRA)}
    if len({prompts[r] for r in ROUNDS})!=1 or len(set(prompts.values()))!=3:
        raise ValueError("Incorrect conditions")
    if summarize()!=read_json(HERE/"run/summary.json"):
        raise ValueError("Results cannot be reconstructed")
    if breadth.summarize()!=read_json(breadth.OUT/"summary.json"):
        raise ValueError("Additional historical results cannot be reconstructed")
    return len(calls)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--record",action="store_true")
    opt=p.parse_args()
    if opt.record:
        save(HERE/"calls.json",trace())
        save(HERE/"records.json",inventory())
    print("Verified",verify(),"archived model replies and the scoped measurements")
