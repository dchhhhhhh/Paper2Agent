"""One additional development pass after the previous blind panels became public."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache
import json
from pathlib import Path

from evidence.verifier_cycle import produce as past, run, assess
from verification_cycle import (patch_prompt, PANEL_RULES, judge_prompt, PATCH, PANEL,
                                JUDGEMENT, sha, encode)
from verification_planner import save, read_json, digest, invoke_model
from verifier_quality import feedback_records

HERE = Path(__file__).resolve().parent
LOGS = past.WORK/"retained_checks_calls"
TASKS = past.TASKS
HISTORY = (*past.STUDY, *past.BLIND)
ARMS = ("p1","p2","p3")
PANELS = ("hold0","hold1","hold2")
BASE = "old"
FRESH = "fresh"

ADVICE = """Keep the full earlier check set, all names, all paired detections and their
scientific meanings. Improve the identifiable cause of incomplete observations with the
smallest necessary general change. A representation can be factored, reordered or distributed
over several operators. Reconstruct the action of the whole map at the actual consumer.
Handle offsets, independent terms, reused tensors and separate sources. Check both its value
and local derivatives, with positive controls. Where a derivative fails, report the most
direct localized evidence available. Do not demand a specific spelling. Preserve coverage
of incorrect rewrites, missing contributions, zeroed or detached paths. Do not replace a
measurement by confidence, ignore error states, match feedback strings or inspect subjects.
The following feedback describes only previously published development runs. It includes
no hidden test, specimen code or model identifier."""
DESIGN = """Design new models around a jointly computed operation in the specified paper.
Provide two distinct, genuinely equivalent implementations, including distributed computation
of a combined map and a different reordering or regrouping with the right inverse. Include
a plausible crossed or missing contribution with unchanged size, another nontrivial
computation error, and a lost derivative localized to only part of the computation among the
four distinct single-mechanism faults. At least one defect should concern a transformation
similar to a correct variant, so rejecting all unfamiliar implementations cannot suffice.
Stay within the paper and API. Use only independent code that you create here. Prefer
unambiguous faults over unmentioned conventions. Provide the required witnesses."""

@lru_cache(maxsize=None)
def origin(task):
    info = read_json(past.HERE/"sealed.json")[task]
    name = info["candidate"]
    src = run.verifier(task,name)
    if digest(src) != info["source"]:
        raise ValueError("Previous decision changed")
    return name,src


@lru_cache(maxsize=None)
def feedback(task):
    arm = origin(task)[0]
    records = []
    for phase in HISTORY:
        data = assess.rows(task,phase,arm)
        cases = run.panel(task,phase)[0]
        for row in feedback_records(cases,data):
            ok = (row["expected"]=="correct" and row["outcome"]=="passed") or row["discriminated"]
            if not ok or row["error"]:
                records.append(row)
    return records


def programs(task):
    return (BASE, *ARMS) if feedback(task) else (BASE,)


def folder(task,key):
    if task not in TASKS or key not in (*PANELS,*ARMS):
        raise ValueError("Unexpected key")
    return HERE/"products"/task/key


def code(task,key):
    if key==BASE:
        return origin(task)[1]
    return folder(task,key)/("subjects.py" if key in PANELS else "verifier.py")


def prompt(task,key,judge=False):
    folder(task,key)
    if key in ARMS:
        if judge or key not in programs(task):
            raise ValueError("No need for modification")
        old = origin(task)[1].read_text(encoding="utf8")
        first = next(k for k in past.ROUNDS if k==origin(task)[0] or
                     origin(task)[0] in past.ARMS[3:] and k==assess.select(task,0)["candidate"])
        public,paper,plan = past.public_text(task,first)
        notes = dict(instruction=ADVICE,observations=feedback(task))
        return "refine",patch_prompt(public,paper,plan,old,notes),PATCH,old
    if (judge or key!=PANELS[0]) and not (HERE/"sealed.json").exists():
        raise ValueError("Wait for candidate selection")
    public,paper,_ = past.public_text(task)
    if judge:
        src = code(task,key).read_text(encoding="utf8")
        return "judge",judge_prompt(public,paper,src),JUDGEMENT,None
    text = PANEL_RULES + DESIGN + "\n" + encode(public) + "\n" + paper
    if key!=PANELS[0]:
        from .experiment import correction
        text += "\nRepair solely from this panel review and measurements\n" + encode(correction(task,key))
    return "cases",text,PANEL,None


def create(task,key,judge):
    dest = folder(task,key)
    dest.mkdir(exist_ok=True,parents=True)
    final = dest/("judge.json" if judge else "freeze.json")
    if final.exists():
        return
    stage,text,schema,prev = prompt(task,key,judge)
    for n in range(3):
        rejected = dest/f"{stage}_invalid{n}.json"
        if rejected.exists():
            continue
        reply = invoke_model(stage=stage,prompt=text,schema=schema,log_dir=LOGS/task/key,timeout=2400)
        meta = dict(task=task,id=key,stage=stage,prompt_sha256=sha(text),response_sha256=sha(reply))
        try:
            obj = json.loads(reply)
            program = past.materialize(stage,obj,prev)
        except (ValueError,KeyError,TypeError,IndexError,SyntaxError) as exc:
            save(rejected,dict(**meta,issue=past.normalize_issue(exc)))
            continue
        if program is not None:
            with code(task,key).open("xb") as stream:
                stream.write(program.encode())
            meta["artifact_sha256"] = sha(program)
            if prev is not None:
                meta["prior_sha256"] = sha(prev)
            obj.pop("python",None)
        save(final,dict(**meta,reply=obj))
        print(task,key,stage,meta.get("artifact_sha256","complete"),flush=True)
        return
    raise ValueError("Could not materialize an artifact")


def commitment():
    hashes={}
    for task in TASKS:
        key=PANELS[0]
        rec=folder(task,key)/"freeze.json"
        out=digest(code(task,key))
        if read_json(rec)["artifact_sha256"]!=out:
            raise ValueError("Initial panel differs")
        hashes[task]=dict(source=out,response=digest(rec))
    return dict(panels=hashes,protocol=digest(HERE/"PROTOCOL.md"),generator=digest(HERE/"generate.py"),
                previous=digest(past.HERE/"records.json"))


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("action",choices=("plan","create","judge","commitment"))
    p.add_argument("targets",nargs="*")
    p.add_argument("--jobs",type=int,choices=range(1,6),default=3)
    opts=p.parse_args()
    if opts.action=="plan":
        for task in TASKS:
            print(task,origin(task)[0],programs(task),len(feedback(task)),"incomplete")
    elif opts.action=="commitment":
        save(HERE/"commitment.json",commitment())
    else:
        jobs=[tuple(s.split("/")) for s in opts.targets]
        if not jobs and opts.action=="create":
            jobs=[(t,k) for t in TASKS for k in (PANELS[0],*programs(t)[1:])]
        if not jobs or len(set(jobs))!=len(jobs):
            raise ValueError("Insufficient or duplicate jobs")
        with ThreadPoolExecutor(max_workers=opts.jobs) as pool:
            work=[pool.submit(create,t,k,opts.action=="judge") for t,k in jobs]
            for result in work:
                result.result()
