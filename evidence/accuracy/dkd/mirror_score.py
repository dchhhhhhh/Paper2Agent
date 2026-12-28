"""Count the same images jointly across classifier fits and inference views."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from . import adjust_score, horizon, raw_score, reshuffle_score
from .score import HERE, ROOT, CODE, sha, read
from .. import pairs
from ..pairs import need

POLICY = HERE/"MIRROR.md"
NAMES = ("24","24-1","24-2","48")
CELLS = ("L","L2","M","M2")
PAIRS = {"training":(0,2), "training_two":(1,3), "inference_L":(0,1),
         "inference_M":(2,3), "one_vs_two":(1,2)}


def paths(root, name):
    need(name in NAMES, "Unexpected condition")
    end = int(name[:2])
    if name in ("24","48"):
        work = root/f"student-{end}-adjusted"
        return end,work,root/f"student-{end}-raw","A",work,"L"
    _,work = reshuffle_score.folders(root,int(name[-1]))
    return end,work,work/"linear","linear",work/"label","label"


def programs():
    return {x.name:sha(x) for x in (HERE/"mirror_run.py", HERE/"mirror_score.py", CODE/"classifier_fit.py",
            CODE/"classifier_update.py", CODE/"student_adjust.py", CODE/"dkd_student.py", CODE/"dkd_flip.py",
            HERE/"reshuffle_evaluate.py", ROOT/"dkd_cpu.py", HERE/"horizon.py", HERE.parent/"pairs.py")}


def selection(trial, origin):
    grid = trial["trials"]
    need(trial["fit_rows"]==80000 and trial["original"]==origin["original"]
         and grid[0]==origin["trials"][0] and [r["size"] for r in grid]==list(adjust_score.GRID)
         and all(r["n"]==10000 and type(r["correct"]) is int and 0<=r["correct"]<=10000
                 and len(bytes.fromhex(r["predicted"]))==32 for r in grid)
         and trial["selected"]==max(grid,key=lambda r:r["correct"]), "Invalid selection or tie break")
    need(0<=trial["gradient_error"]<1e-10 and 0<=trial["solve_gap"]<1e-7
         and 0<=trial["equation_error"]<1e-10 and 1e-14<trial["original_rms"]<np.inf
         and 0<trial["lambda_value"]<np.inf and all(len(bytes.fromhex(trial[k]))==32
         for k in ("head","direction","original")), "Invalid classifier gradient or update")
    return trial["selected"]["size"]


def check_fit(root, name, official=False):
    n, work, raw, key, _, _ = paths(root, name)
    if name in ("24","48"):
        adjust_score.check_fit(root,n,official)
    else:
        reshuffle_score.plans(root,int(name[-1]),official)
    dest = root/"mirror"/name
    net = read(raw/"plan.json")["arms"][key]["snapshot"]
    old = read(work/"plan.json")
    cache = read(work/"student/fingerprints.json")["inputs"]
    data = read(dest/"fit/fingerprints.json")
    mirror = data["inputs"]
    width = mirror["pins"]["width_flip"]
    params = read(dest/"plan.json")
    need(mirror==dict(cache,images=40000,pins=dict(cache["pins"],width_flip=width))
         and cache["model"]==net and cache["images"]==50000 and len(bytes.fromhex(width))==32
         and set(data["files"])=={"features","scores"}
         and all(len(bytes.fromhex(v))==32 for v in data["files"].values()), "Wrong reflected features")
    need(params["programs"]==programs() and params["policy"]==sha(POLICY) and params["condition"]==name
         and params["test_used_for_selection"] is False and params["test"]==old["test"]
         and params["training"]==cache["pins"]["split"] and params["parent"]==sha(work/"plan.json")
         and params["original"]==sha(work/"student/fingerprints.json") and params["epoch"]==n
         and params["reflected"]==sha(dest/"fit/fingerprints.json") and set(params["arms"])=={"M"},
         "Wrong data, parent, epoch or program")
    trial = params["adjustment"]
    size = selection(trial,old["adjustment"])
    meta = params["arms"]["M"]
    snap = meta["snapshot"]
    names = params["updated"]
    need(snap["buffers"]==net["buffers"] and snap["parameter_count"]==net["parameter_count"]
         and len(bytes.fromhex(meta["weight"]))==32 and (net!=snap)==bool(size)==(trial["original"]!=trial["head"])
         and ((size and len(names)==2 and names[0].endswith(".weight") and names[1]==names[0][:-6]+"bias")
              or (not size and names==[])), "Inconsistent classifier change")
    return dict(plan=sha(dest/"plan.json"), step=size, reflection=width)


def lock(root, official=False):
    need(read(root/"shuffle/lock.json")==reshuffle_score.lock(root), "Wrong sampling variants")
    signatures = {name:check_fit(root,name,official) for name in NAMES}
    need(len({s["reflection"] for s in signatures.values()})==1, "Reflected different images")
    return signatures


def require_lock(root, official=False):
    need(read(root/"mirror/lock.json")==lock(root,official), "Freeze all conditions before evaluation")


def combine(data, entries):
    matrix = np.asarray(data)
    need(matrix.shape==(100,16) and matrix.dtype.kind in "iu" and np.all((matrix>=0)&(matrix<=100))
         and np.all(matrix.sum(1)==100) and len(entries)==4, "Invalid joint table")
    table = matrix.astype(np.int64)
    scores = table@horizon.BITS
    for i,(label,stats,_,counts) in enumerate(entries):
        need(label==("original","two_views")[i%2] and scores[:,i].tolist()==counts
             and int(scores[:,i].sum())==stats["hits"], "Wrong class or view totals")
    effects = {}
    for tag,(i,j) in PAIRS.items():
        _,a,x,_ = entries[i]
        _,b,y,_ = entries[j]
        row = raw_score.pair_check(horizon.marginal(table,i,j), x,y,a["hits"],b["hits"])
        row.pop("data")
        effects[tag] = row
    change = horizon.interaction(table)
    diff = int(scores.sum(0)@np.array([1,-1,-1,1]))/100
    need(change["delta_pp"]==diff, "Interaction mismatch")
    return dict(top1={k:int(v)/100 for k,v in zip(CELLS,scores.sum(0),strict=True)},
                effects=effects, interaction=change, data=data)


def summarize(root, official=False, write=False):
    require_lock(root,official)
    path = root/"mirror/paired.json"
    prior = read(path) if path.is_file() else None
    need(official or prior is not None, "Use local official labels for the initial comparison")
    if official:
        from verify_dkd_cpu import load_test
        file = ROOT/"examples/reproducebench/dkd/materials/cifar-100-python/test"
        need(sha(file)==read(root/"student-24-raw/plan.json")["test"], "Unexpected test set")
        _,truth = load_test(file)
    result = dict(lock=sha(path.parent/"lock.json"), primary="48/training", order=list(CELLS), cases={})
    for name in NAMES:
        n,_,raw,key,old,old_key = paths(root,name)
        new = path.parent/name
        entries = [*adjust_score.predictions(old,old_key,n), *adjust_score.predictions(new,"M",n)]
        if read(new/"plan.json")["adjustment"]["selected"]["size"]==0:
            need(all(x[1]==y[1] for x,y in zip(adjust_score.predictions(raw,key,n),entries[2:],strict=True)),
                 "Zero update changed predictions")
        data = (horizon.joint([e[2] for e in entries],truth) if official else prior["cases"][name]["data"])
        result["cases"][name] = dict(compare=sha(old/"verified.json"), student=sha(new/"verified.json"),
                                    **combine(data, entries))
    if prior is not None:
        need(prior==result, "Published results changed")
    elif write and official:
        with path.open("x",encoding="utf8",newline="\n") as f:
            json.dump(result,f,allow_nan=False,separators=(",",":"))
            f.write("\n")
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root",type=Path,default=HERE)
    p.add_argument("--official",action="store_true")
    p.add_argument("--write",action="store_true")
    p.add_argument("--fit-only",action="store_true")
    a = p.parse_args()
    if a.write and (not a.official or a.fit_only):
        p.error("Writing needs --official and all evaluation artifacts")
    if a.fit_only:
        require_lock(a.root,a.official)
        print({k:r["step"] for k,r in read(a.root/"mirror/lock.json").items()})
    else:
        for k,v in summarize(a.root,a.official,a.write)["cases"].items():
            print(k,v["top1"])
            for tag,row in v["effects"].items():
                print(tag, row["pairs"], row["interval_pp"])
            print("interaction",v["interaction"]["delta_pp"],v["interaction"]["interval_pp"])
