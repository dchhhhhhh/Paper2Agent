"""Collect independent matched challenges and repair proposals from frozen prior data."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache
import json
from pathlib import Path

from evidence.verifier_cycle import produce as past, run, assess
from verification_cycle import (patch_prompt, PANEL_RULES, judge_prompt, PATCH, PANEL,
                                JUDGEMENT, sha, encode)
from verification_planner import save, read_json, digest, invoke_model
from matched_evidence import measure, contrasts
from evidence.retained_checks import experiment as prior

HERE = Path(__file__).resolve().parent
LOGS = past.WORK/"matched_controls_calls"
TASKS = past.TASKS
HISTORY = (*past.STUDY, *past.BLIND)
ARMS = ("u1","u2","u3")
PANELS = ("hold0","hold1","hold2")
BASE = "old"
FRESH = "fresh"

DEVELOPMENT = "development"
# Lineage metadata belongs to scoring. The probes neither receive it nor inspect subjects.
LINEAGE = {
    "simvp": dict(m1="eq1", m2="eq1", m3="eq2", m4="base"),
    "tdgnn": dict(m1="eq2", m2="base", m3="base", m4="base"),
}
PARENTS = dict(m1="eq1", m2="eq2", m3="eq2", m4="base")

ADVICE = """Preserve all previous check names, scientific meanings, positive controls and
valid detections. Repair the underlying blind spots using discriminating observations.
Do not match feedback strings or rely on program names, class names or implementation identity.
A complete sum or a correct output shape does not establish that each term read its
own required input. Identify each source independently and test its causal effect on the
real consumer, with competing sources clamped and multiple informative settings. Check
the location of nonlinear operations. For packed, reordered or padded operators, probe
effective support, coordinate correspondence, grouping and routing of distinct contributions,
including how they reach the next transformation. Impulse responses, independent tags,
local derivatives or reconstruction of the effective map can distinguish a true permutation
from a wrong input assignment. Use small shapes and keep measurements vectorized.
A failing test that also fails on the valid close counterpart has not identified that
fault. Fix the observation itself. Do not hide failure as uncertainty or remove coverage.
Keep localized gradient controls. Explain the smallest independent evidence in the checks.
The attached earlier development observations do not contain any unseen tests or source."""
LINKAGE = """Required close control for each incorrect implementation:
m1 changes eq1, m2 and m3 each independently change eq2, m4 changes base.
Each must keep the same code path as its specified correct counterpart except for ONE
local change of meaning. Verify these exact relationships and include the counterpart
in the description of each fault."""
DESIGN = """Create a new challenge independently, with no knowledge of earlier tests.
Make eq1 a factored expression of a joint computation and eq2 a genuinely distinct
fused or regrouped operation with a nontrivial coordinate mapping. Vary representations
creatively. Prefer e.g. reversed, interleaved or partitioned contributions restored to
the right coordinates. Avoid vacuous rearrangements. m1 should subtly misassign an
input contribution. m2 should have a routing error. m3 changes another required term
in the regrouped computation. m4 changes only a local derivative while retaining the
complete forward value. Keep all four faults independently identifiable and inside
the paper and public API. Do not introduce a fault by changing an unspecified convention.
Include shared initialization, identical input probes and aligned witnesses.\n""" + LINKAGE
REVIEW = LINKAGE + """
Independently check the actual code ancestry and not just descriptions. Use invalid
or uncertain for any claim missing its required correct comparator or violating this
single change constraint. State the actual relation in your reasoning.\n"""


@lru_cache(maxsize=None)
def origin(task):
    info = read_json(prior.HERE/"sealed.json")["selection"][task]
    name = info["candidate"]
    src = prior.approved(task,name)
    if digest(src) != info["sources"][name]:
        raise ValueError("Previous decision changed")
    return name,src


@lru_cache(maxsize=None)
def feedback(task):
    cases = prior.panel(task,FRESH)[1]
    data = prior.rows(prior.RUN,task,FRESH,origin(task)[0])
    parents = LINEAGE[task]
    if measure(cases,data,parents)["qualified"]:
        return []
    return contrasts(cases,data,parents)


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
        original = read_json(past.HERE/"sealed.json")[task]["candidate"]
        first = original if original in past.ROUNDS else assess.select(task,0)["candidate"]
        public,paper,plan = past.public_text(task,first)
        notes = dict(instruction=ADVICE,observations=feedback(task))
        return "refine",patch_prompt(public,paper,plan,old,notes),PATCH,old
    if (judge or key!=PANELS[0]) and not (HERE/"sealed.json").exists():
        raise ValueError("Wait for candidate selection")
    public,paper,_ = past.public_text(task)
    if judge:
        src = code(task,key).read_text(encoding="utf8")
        return "judge",REVIEW + judge_prompt(public,paper,src),JUDGEMENT,None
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
                scoring=digest(HERE.parents[1]/"matched_evidence.py"),previous=digest(prior.HERE/"records.json"))


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("action",choices=("plan","create","judge","commitment"))
    p.add_argument("targets",nargs="*")
    p.add_argument("--jobs",type=int,choices=range(1,6),default=3)
    opts=p.parse_args()
    if opts.action=="plan":
        for task in TASKS:
            print(task,origin(task)[0],programs(task),len(feedback(task)),"development contrasts")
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
