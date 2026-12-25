"""Generate from pinned public material in isolated CLI sessions. No model has file tools."""
import argparse
import ast
from concurrent.futures import ThreadPoolExecutor, as_completed
import json
from pathlib import Path
import re

from verification_planner import (basis, book, digest, invoke_model, load_plan, read_json,
                                  read_paper, save, validate)
from verification_cycle import (KEYS, LABELS, STYLES, PATCH, PANEL, JUDGEMENT, sha, apply_edits,
                                panel_prompt, patch_prompt, judge_prompt)
from verifier_design import GUIDANCE
from evidence.verification_upgrade.generate import ROOT, TASKS, ROUNDS, HERE as PREV, sources
from evidence.verification_upgrade.provenance import PREFIX

HERE = Path(__file__).resolve().parent
BASE = HERE / "products"
WORK = ROOT.parent / "work"
LOGS = WORK / "cycle_calls"
CACHE = WORK / "verification_upgrade_calls"
PANELS = tuple(STYLES)
BLIND = PANELS[1:]
STUDY = ("regression","holdout","audit","challenge")
ARMS = (*ROUNDS, "fix1", "fix2")
BASELINE = tuple("prev_"+r for r in ROUNDS)


def frozen():
    paths = [HERE / "produce.py", HERE / "PROTOCOL.md", ROOT / "verification_cycle.py",
             ROOT / "verifier_design.py", ROOT / "model_call.py", PREV / "inputs.json",
             PREV / "records.json", PREV / "samples.json"]
    for task in TASKS:
        paths.append(PREV/"decisions"/(task+".json"))
        for rep in ROUNDS:
            card, api, ext = sources(task,rep)
            paths.extend([card,api, ext/"mechanisms.json", PREV/"generated"/task/rep/"freeze.json",
                          PREV/"generated"/task/rep/"verifier.py"])
    return {p.relative_to(ROOT).as_posix():digest(p) for p in paths}


def public_text(task, rep="r1", cache=CACHE):
    card,api,ext = sources(task,rep)
    task_plan = load_plan(card)
    public = basis(task_plan, read_json(api))
    plan = read_json(ext/"mechanisms.json")
    frozen_call = read_json(PREV/"generated"/task/rep/"freeze.json")
    for k,f in (("paper",task_plan.paper_path),("card",card),("api",api),("spec",ext/"mechanisms.json")):
        if digest(f)!=frozen_call[k+"_sha256"]:
            raise ValueError("Paper, task, interface or plan drift")
    archived = list((cache/task/rep).glob("*/prompt.txt"))
    if archived:
        path,=archived
        raw = path.read_text(encoding="utf8")
        prefix = PREFIX + GUIDANCE + json.dumps(dict(public=public, review=plan),
                                                 ensure_ascii=False,sort_keys=True) + "\n"
        if not raw.startswith(prefix):
            raise ValueError("Unknown cached prompt preamble")
        paper = raw[len(prefix):]
    else:
        pages = read_paper(task_plan)
        validate(plan,pages)
        paper = book(pages)
    if not paper.startswith("[PDF page 1]\n") or sha(GUIDANCE + json.dumps(
            dict(public=public,review=plan),ensure_ascii=False,sort_keys=True)+"\n"+paper)!=frozen_call["prompt_sha256"]:
        raise ValueError("Paper text differs from original")
    return public,paper,plan


def prior(task, rep):
    d=PREV/"generated"/task/rep
    code=(d/"verifier.py").read_text(encoding="utf8")
    if sha(code)!=read_json(d/"freeze.json")["artifact_sha256"]:
        raise ValueError("Prior verifier drift")
    return code


def folder(task, key, n=0):
    if task not in TASKS or key not in (*PANELS,*ARMS) or n not in (0,1,2):
        raise ValueError("Unknown generation")
    return BASE/task/key/str(n)


def code_path(task, key, n=0):
    return folder(task,key,n)/("subjects.py" if key in PANELS else "verifier.py")


def prompt(task,key,n=0,review=False):
    target=folder(task,key,n)
    if key in BLIND and n>0 or review and key in BLIND:
        if not (HERE/"sealed.json").exists():
            raise ValueError("Blind panels are sealed until selection")
    if key in PANELS:
        public,paper,_=public_text(task)
        if review:
            return "judge",judge_prompt(public,paper,code_path(task,key,n).read_text(encoding="utf8")),JUDGEMENT,None
        chosen=read_json(PREV/"decisions"/(task+".json"))["selected"]
        old=prior(task,chosen[-2:]) if key=="challenge" else None
        feedback=None
        if n>0:
            from .panels import repair_data
            feedback=repair_data(task,key,n-1)
        return "cases",panel_prompt(public,paper,key,old,feedback),PANEL,None
    if n or review:
        raise ValueError("Invalid verifier request")
    if key in ROUNDS:
        rep,previous,feedback=key,prior(task,key),None
    else:
        from .assess import revision_data
        rep,previous,feedback=revision_data(task,key)
    public,paper,plan=public_text(task,rep)
    return "improve" if feedback is None else "refine",patch_prompt(public,paper,plan,previous,feedback),PATCH,previous


def materialize(stage, obj, previous):
    if stage=="judge":
        if sorted(r["key"] for r in obj["findings"])!=sorted(KEYS):
            raise ValueError("Incomplete jury")
        return None
    if stage=="cases":
        code=obj["python"].strip()+"\n"
        tree=ast.parse(code)
        fields=[s for s in tree.body if isinstance(s,ast.Assign) and any(isinstance(v,ast.Name)
                                                               and v.id=="CASES" for v in s.targets)]
        if len(fields)!=1 or not {"subject","witness"}<={s.name for s in tree.body if isinstance(s,ast.FunctionDef)}:
            raise ValueError("Missing CASES, subject or witness")
        return code
    return apply_edits(previous,obj["edits"])


def normalize_issue(exc):
    if isinstance(exc,SyntaxError):
        return "SyntaxError at patched line %s: %s" % (exc.lineno, exc.msg)
    return type(exc).__name__ + ": " + str(exc)[:120]


def create(task,key,n=0,review=False):
    if frozen()!=read_json(HERE/"inputs.json"):
        raise ValueError("Changed inputs")
    stage,body,schema,previous=prompt(task,key,n,review)
    base=folder(task,key,n)
    target=base/("judge.json" if review else "freeze.json")
    if target.exists():
        print("Existing", task,key,n,stage,flush=True)
        return
    base.mkdir(parents=True,exist_ok=True)
    log=LOGS/task/key/str(n)
    for attempt in range(3):
        err=base/f"{stage}{attempt}.json"
        if err.exists():
            problem=read_json(err)["issue"]
            body+="\nPrevious reply could not be applied: "+problem+". Correct formatting, preserve the same scientific task.\n"
            continue
        raw=invoke_model(stage=stage,prompt=body,log_dir=log,schema=schema,timeout=2400)
        record=dict(stage=stage,task=task,key=key,version=n,prompt_sha256=sha(body),response_sha256=sha(raw))
        obj=json.loads(raw)
        try:
            code=materialize(stage,obj,previous)
        except (ValueError,SyntaxError,KeyError,IndexError) as exc:
            problem=normalize_issue(exc)
            save(err,dict(**record,issue=problem))
            body+="\nPrevious reply could not be applied: "+problem+". Correct formatting, preserve the same scientific task.\n"
            continue
        if code is not None:
            path=code_path(task,key,n)
            with path.open("xb") as f:
                f.write(code.encode("utf8"))
            record["artifact_sha256"]=digest(path)
            if previous is not None:
                record["prior_sha256"]=sha(previous)
            obj.pop("python",None)
        save(target,dict(**record,reply=obj))
        print("Generated",task,key,n,stage,record.get("artifact_sha256",""),flush=True)
        return
    raise RuntimeError("Unusable model replies")


def run(pairs, jobs, review=False):
    failed=[]
    with ThreadPoolExecutor(max_workers=jobs) as pool:
        futures={pool.submit(create,*item,review):item for item in pairs}
        for future in as_completed(futures):
            try:
                future.result()
            except Exception as exc:
                failed.append(futures[future])
                print("Unfinished",futures[future],type(exc).__name__,str(exc)[:220],flush=True)
    if failed:
        raise SystemExit(1)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("jobspec",nargs="+",help="task/key or task/key/version")
    p.add_argument("--jobs",type=int,choices=range(1,7),default=4)
    p.add_argument("--review",action="store_true")
    opt=p.parse_args()
    batch=[]
    for s in opt.jobspec:
        parts=s.split("/")
        if len(parts) not in (2,3):
            p.error("Bad request")
        batch.append((*parts[:2],int(parts[2]) if len(parts)>2 else 0))
    if len(set(batch))!=len(batch):
        p.error("Duplicate job")
    run(batch,opt.jobs,opt.review)
