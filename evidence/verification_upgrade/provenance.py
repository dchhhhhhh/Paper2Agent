"""Audit model requests and local source bytes without storing PDF text in Git."""
import argparse
import ast
import hashlib
import json
from pathlib import Path

from verifier_design import PROGRAM, request
from .executor import EXTRA, NEW, HERE, TASKS, digest, read_json, save, source
from .generate import frozen, sources

PREFIX = ("Return your answer directly. Use only the material in this request. "
          "Do not use tools, read local files, browse, or execute commands.\n\n")


def review(task, arm, sha):
    """Record a specific integrity digest only after examining the submitted program."""
    path=source(task,arm)
    record=read_json(path.parent/"freeze.json")
    if not record["parsed"] or digest(path)!=sha or record["artifact_sha256"]!=sha:
        raise ValueError("Unreviewed source")
    tree=ast.parse(path.read_text(encoding="utf-8"))
    modules=set()
    for node in ast.walk(tree):
        if isinstance(node,ast.Import):
            modules.update(alias.name for alias in node.names)
        if isinstance(node,ast.ImportFrom):
            if node.level:
                raise ValueError("Unexpected relative import")
            modules.add(node.module or "")
        if isinstance(node,ast.Call) and isinstance(node.func,ast.Name):
            if node.func.id in {"eval","exec","open","compile","__import__","globals","locals","vars","input","print"}:
                raise ValueError("Unexpected call")
    if any(mod.split(".")[0] not in {"torch","math","numpy"} for mod in modules):
        raise ValueError("Unexpected module")
    target=HERE/"reviews"/task/(arm+".json")
    target.parent.mkdir(parents=True,exist_ok=True)
    save(target,dict(approved_sha256=sha, imports=sorted(modules)))


def audit(logs):
    if frozen()!=read_json(HERE/"inputs.json"):
        raise ValueError("Design drift")
    records=[]
    sessions=set()
    for task in TASKS:
        for arm in (*NEW,EXTRA):
            path=source(task,arm)
            if arm==EXTRA and not path.exists():
                continue
            label=arm.removeprefix("new_")
            rep, feedback=label,None
            if arm==EXTRA:
                from .assessment import feedback as rebuild
                rep, feedback=rebuild(task)
            public, expected=request(*sources(task,rep),feedback=feedback)
            folder=logs/task/label
            meta,=folder.glob("*/call.json")
            record=read_json(meta)
            if (record["status"]!="completed" or record["thread_id"] in sessions
                    or record["stage"]!=("revise" if feedback else "design")):
                raise ValueError("Call did not complete in an independent session")
            sessions.add(record["thread_id"])
            prompt=(meta.parent/"prompt.txt").read_text(encoding="utf8")
            if prompt!=PREFIX+public or read_json(meta.parent/"output-schema.json")!=PROGRAM:
                raise ValueError("Unexpected source in prompt")
            raw=(meta.parent/"response.txt").read_text(encoding="utf8")
            obj=json.loads(raw)
            if (obj.pop("python").strip()+"\n").encode()!=path.read_bytes() or obj!=read_json(path.parent/"scope.json"):
                raise ValueError("Changed program")
            expected.update(response_sha256=hashlib.sha256(raw.encode()).hexdigest(),artifact_sha256=digest(path),parsed=True)
            if read_json(path.parent/"freeze.json")!=expected:
                raise ValueError("Digest mismatch")
            records.append(dict(task=task,arm=arm,plan=rep,material="public+calibration" if feedback else "public",
                                **expected,**{k:record[k] for k in ("attempt_id","started_utc","finished_utc","provider",
                                                                    "requested_model","usage")}))
    if len(list(logs.rglob("call.json")))!=len(records):
        raise ValueError("Additional model attempts")
    return records


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--logs",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    opts=p.parse_args()
    calls=audit(opts.logs)
    save(opts.out,calls)
    print("Verified", len(calls), "independent sessions and archived sources")
