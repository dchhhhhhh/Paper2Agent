"""Paired, pre-registered compositional challenge. Labels are not passed to run_case."""
import argparse
from copy import deepcopy
from pathlib import Path
import random

from run_experiment import exclusive_run
from paperflow.catalog import read, sha, PROFILES, ROOT
from paperflow.operators import SPACES, lower
from paperflow.store import signature
from paperflow.training import save, check
from .cases import cases, edit, cuts
from .replay import run_case, stage

SEED = 917037
HERE = Path(__file__).parent
PINNED = ["generation","validation","differential","reconnect","operators"]


def reorder(graph,rng):
    """Choose a random legal topological order. Keep every argument in place."""
    result = {}
    for name,program in graph.items():
        names = {k:k for k in SPACES[name][0]}
        remaining = dict(enumerate(program["steps"]))
        steps = []
        while remaining:
            ready = [i for i,e in remaining.items() if all(k in names for k in e["args"])]
            chosen = rng.choice(ready)
            e = remaining.pop(chosen)
            names[f"v{chosen}"] = f"v{len(steps)}"
            steps.append(dict(op=e["op"],args=[names[k] for k in e["args"]]))
        result[name] = dict(steps=steps,outputs=[names[k] for k in program["outputs"]])
    return result


def controls(p,source,rng):
    if p.key=="itransformer":
        for i,j,flip in [(0,2,False),(1,2,True),(2,5,False),(0,5,True)]:
            g = edit(source,"attention",0,i,"swap","swap")
            g["block"]["steps"][j]["args"].reverse()
            if flip:
                g["block"]["steps"][7-j]["args"].reverse()
            yield reorder(g,rng)
    else:
        for i in range(4):
            g = deepcopy(source)
            if i%2:
                for j in (5,12):
                    g["loss"]["steps"][j]["args"].reverse()
            if i>=2:
                g = edit(g,"loss",0,0,"stop_logits")
            yield reorder(g,rng)


def corpus():
    rng = random.Random(SEED)
    seen = {x["graph"] for x in read(HERE/"evaluation.json")}
    for key,p in PROFILES.items():
        for pair,base in enumerate(controls(p,cases(p)[0].programs,rng)):
            pool = []
            for part,program in base.items():
                if len(program["steps"])+4 > SPACES[part][3]:
                    continue
                for family,label,added in cuts(base,part):
                    if family != "cut":
                        continue
                    _,pos,arg = label.split("-")
                    pos = int(pos)
                    pool.append((part,pos,int(arg),added[part]["steps"][pos]["op"]))
            first = rng.choice(pool)
            second = rng.choice([k for k in pool if k[:2]!=first[:2]])
            for category,moves in [("control",[]),("single",[first]),("chain",[first]*2),
                                   ("two",[first,second]),("over",[first]*4)]:
                g = base
                for part,pos,arg,op in sorted(set(moves),reverse=True):
                    count = moves.count((part,pos,arg,op))
                    g = edit(g,part,pos,arg,*([op]*count))
                lower(p,g)
                token = signature(g)
                check(token not in seen, "Duplicate case")
                seen.add(token)
                yield dict(profile=key,pair=pair,category=category,graph=token,expected=signature(base)),g


def manifest():
    pins = {name:sha(ROOT/"paperflow"/(name+".py")) for name in PINNED}
    for name in ("stress.py","cases.py","STRESS.md","replay.py"):
        pins[name] = sha(HERE/name)
    return dict(seed=SEED,pins=pins,cases=[m for m,_ in corpus()])


def score(rows):
    groups = {}
    for row in rows:
        g = groups.setdefault(row["category"],dict(n=0,initial_pass=0,hold=0,passed=0,
                                                   preserved=0,reconnected=0,replacement=0))
        g["n"] += 1
        g["initial_pass"] += row["new"]=="pass"
        g["hold"] += row["final"]=="hold"
        g["passed"] += row["final"]=="pass"
        g["preserved"] += row["final"]=="pass" and row["expected"]==row["last_graph"]
        g["reconnected"] += "path_repair" in row["origins"]
        g["replacement"] += "reviewed_replacement" in row["origins"]
    return groups


def evaluate(root,protocol):
    lock = read(HERE/"stress-manifest.json")
    check(lock == manifest(),"Generation or repair policy changed after registration")
    rows = []
    with exclusive_run(root):
        parents = {key:stage(key,root) for key in PROFILES}
        for info, graph in corpus():
            # Only the task, candidate, root and frozen protocol cross the evaluation boundary.
            record = run_case(parents[info["profile"]],graph,root,protocol)
            location = root/("case-"+record["graph"][:18])/"artifacts"
            index = len(record["repairs"])
            last = signature(read(location/f"r{index}.json"))
            origins = [read(location/f"r{i+1}.source.json")["origin"] for i in range(index)]
            check(record["graph"] == info["graph"],"Mismatched input")
            rows.append(dict(**info, last_graph=last, origins=origins, **{
                k:v for k,v in record.items() if k!="graph"}))
            save(root/"stress.json",rows)
            print(protocol,len(rows),info["profile"],info["category"],record["new"],record["final"],flush=True)
    print(score(rows))


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--register",action="store_true")
    parser.add_argument("--protocol",type=int,choices=(1,2))
    parser.add_argument("--out",type=Path)
    args=parser.parse_args()
    if args.register:
        path=HERE/"stress-manifest.json"
        check(not path.exists(),"Already frozen")
        save(path,manifest())
        print(sha(path))
    elif args.out and args.protocol:
        evaluate(args.out,args.protocol)
    else:
        parser.error("Supply --register once, or --protocol and --out")
