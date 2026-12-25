"""Human safety receipt and model-independent quality gate for generated fixtures."""
import argparse
import ast
from collections import Counter
import math
from .produce import (KEYS, LABELS, PANELS, BLIND, HERE, digest, save, read_json,
                      code_path, folder)

SEEDS = (5021,6089,7207)
# All probes normalize by the larger of one and the reference magnitudes.
ROUNDING = 2e-5
CONTRADICTION = 5e-5


def unlocked(key):
    if key in BLIND and not (HERE/"sealed.json").is_file():
        raise ValueError("Do not inspect the holdout before final selection")


def local_record_copies(tree):
    """Only the vars(a).update(vars(b)) idiom for two local, plain record instances."""
    plain={s.name for s in tree.body if isinstance(s,ast.ClassDef)
           and not (s.bases or s.keywords or s.decorator_list)
           and len(s.body)==1 and isinstance(s.body[0],ast.Pass)}
    allowed=set()
    for fn in (n for n in ast.walk(tree) if isinstance(n,ast.FunctionDef)):
        writes=Counter(n.id for n in ast.walk(fn)
                       if isinstance(n,ast.Name) and isinstance(n.ctx,ast.Store))
        obj={}
        for n in ast.walk(fn):
            if (isinstance(n,ast.Assign) and len(n.targets)==1 and isinstance(n.targets[0],ast.Name)
                    and isinstance(n.value,ast.Call) and isinstance(n.value.func,ast.Name)
                    and not (n.value.args or n.value.keywords) and n.value.func.id in plain
                    and writes[n.targets[0].id]==1):
                obj[n.targets[0].id]=(n.value.func.id,n.lineno)
        for call in ast.walk(fn):
            if not (isinstance(call,ast.Call) and isinstance(call.func,ast.Attribute)
                    and call.func.attr=="update" and len(call.args)==1 and not call.keywords):
                continue
            vals=(call.func.value,call.args[0])
            if all(isinstance(x,ast.Call) and isinstance(x.func,ast.Name) and x.func.id=="vars"
                   and len(x.args)==1 and not x.keywords and isinstance(x.args[0],ast.Name)
                   and x.args[0].id in obj and obj[x.args[0].id][1]<call.lineno for x in vals):
                if len({obj[x.args[0].id][0] for x in vals})==1:
                    allowed.update(x.func for x in vals)
    return allowed


def inspect_source(text):
    tree=ast.parse(text)
    copies=local_record_copies(tree) if "vars" in text else set()
    imports=set()
    forbidden={"eval","exec","compile","open","print","help","input","globals","locals",
               "vars","breakpoint","__import__","exit","quit","execfile"}
    blocked={"load","save","loadtxt","savetxt","fromfile","tofile","from_file","memmap",
             "system","popen","ctypes","subprocess","requests","distributed","multiprocessing",
             "load_library","cpp_extension","__globals__","__subclasses__","__builtins__",
             "hub","package","serialization","savez","savez_compressed","cuda","to_pickle"}
    for node in ast.walk(tree):
        if isinstance(node,ast.Import):
            imports.update(x.name for x in node.names)
        if isinstance(node,ast.ImportFrom):
            if node.level or not node.module or any(x.name in blocked or x.name=="*" for x in node.names):
                raise ValueError("Unsupported import")
            imports.add(node.module)
        if isinstance(node,ast.Name) and node.id in forbidden|{"__builtins__"} and node not in copies:
            raise ValueError(f"Unsupported name {node.id}")
        if isinstance(node,ast.Attribute) and node.attr in blocked:
            raise ValueError(f"Unsupported attribute {node.attr}")
    if not imports.issubset({"torch","torch.nn","torch.nn.functional","torch.overrides","math","numpy"}):
        raise ValueError(f"Unreviewed import set: {sorted(imports)}")
    return sorted(imports)


def approve(task,key,n,sha):
    unlocked(key)
    d=folder(task,key,n)
    src=code_path(task,key,n)
    if sha!=digest(src) or read_json(d/"freeze.json")["artifact_sha256"]!=sha:
        raise ValueError("Source changed after inspection")
    info=dict(sha256=sha,imports=inspect_source(src.read_text(encoding="utf8")))
    save(d/"review.json",info)


def checked(task,key,n=0):
    unlocked(key)
    d=folder(task,key,n)
    path=code_path(task,key,n)
    stamp=read_json(d/"review.json")
    if digest(path)!=stamp["sha256"] or read_json(d/"freeze.json")["artifact_sha256"]!=stamp["sha256"]:
        raise ValueError("Code differs from safety receipt")
    if inspect_source(path.read_text(encoding="utf8"))!=stamp["imports"]:
        raise ValueError("Import drift")
    return path


def quality(cases,witnesses,findings):
    if tuple(cases)!=KEYS or any(set(cases[k])!={"label","description","basis"}
        or cases[k]["label"]!=LABELS[k] or not all(isinstance(x,str) and x.strip()
            for x in cases[k].values()) for k in KEYS):
        raise ValueError("Malformed case catalog")
    if len(witnesses)!=len(SEEDS) or any(set(w)!=set(KEYS[1:]) for w in witnesses):
        raise ValueError("Incomplete witnesses")
    if sorted(x["key"] for x in findings)!=sorted(KEYS):
        raise ValueError("Incomplete independent review")
    judged={x["key"]:x["status"] for x in findings}
    reasons={k:[] for k in KEYS}
    ratios={}
    for k in KEYS:
        if judged[k]!="valid":
            reasons[k].append("independent review: "+judged[k])
        if k=="base":
            continue
        vals=[]
        for item in witnesses:
            v=item[k]
            if set(v)!={"forward","gradient","scale"} or any(
                type(x) not in (float,int) or not math.isfinite(x) or x<0 for x in v.values()
            ) or v["scale"]<1:
                raise ValueError("Bad witness metrics")
            vals.append(max(v["forward"],v["gradient"])/v["scale"])
        ratios[k]=vals
        if LABELS[k]=="correct" and max(vals)>ROUNDING:
            reasons[k].append("unexpected deviation from base")
        if LABELS[k]=="incorrect" and sum(x>=CONTRADICTION for x in vals)<2:
            reasons[k].append("insufficient measured difference")
    keep=[k for k in KEYS if not reasons[k] and not reasons["base"]]
    labels=Counter(LABELS[k] for k in keep)
    return dict(reasons=reasons, kept=keep, ratios=ratios, complete=len(keep)==len(KEYS),
                usable=labels["correct"]>=2 and labels["incorrect"]>=1)


def assess(task,key,n):
    from .run import isolated
    if key not in PANELS:
        raise ValueError("Expected panel")
    d=folder(task,key,n)
    path=checked(task,key,n)
    verdict=read_json(d/"judge.json")["reply"]
    res=isolated(["witness",task,key,n,digest(path)])
    try:
        if "error" in res:
            raise ValueError("Witness execution failed")
        stats=quality(res["cases"],res["witnesses"],verdict["findings"])
    except (ValueError,KeyError,TypeError) as exc:
        stats=dict(complete=False,usable=False,reasons={"validation":str(exc)},kept=[])
    record=dict(source=digest(path),seeds=SEEDS,inspection=digest(d/"judge.json"),evidence=res,**stats)
    save(d/"quality.json", record)
    print(task,key,n,stats["kept"],{k:v for k,v in stats["reasons"].items() if v},flush=True)
    if "error" in res:
        print(res["detail"][-340:])


def repair_data(task,key,n):
    d=folder(task,key,n)
    result=read_json(d/"quality.json")
    if result["complete"] or n>=2:
        raise ValueError("Panel repair not allowed")
    raw=result["evidence"]
    return dict(previous=checked(task,key,n).read_text(encoding="utf8"),
                judgment=read_json(d/"judge.json")["reply"],
                reasons=result["reasons"], probes=raw.get("witnesses",[]),
                execution=raw.get("detail","")[-420:],
                thresholds=dict(correct_max=ROUNDING,mutation_min=CONTRADICTION,required_seeds=2))


def accepted(task,key):
    unlocked(key)
    for n in range(3):
        d=folder(task,key,n)
        outcome=read_json(d/"quality.json")
        path=checked(task,key,n)
        if outcome["source"]!=digest(path) or outcome["inspection"]!=digest(d/"judge.json"):
            raise ValueError("Panel inputs changed")
        if outcome["complete"] or n==2:
            if not outcome["usable"]:
                raise ValueError("Unusable panel")
            raw=outcome["evidence"]
            actual=quality(raw["cases"],raw["witnesses"],read_json(d/"judge.json")["reply"]["findings"])
            if actual!= {k:outcome[k] for k in actual}:
                raise ValueError("Panel changed")
            return n,{k:raw["cases"][k] for k in actual["kept"]}


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("operation",choices=["approve","assess"])
    parser.add_argument("entries",nargs="+",help="task/key/version[/digest]")
    a=parser.parse_args()
    for item in a.entries:
        t,k,v,*rest=item.split("/")
        if a.operation=="approve":
            approve(t,k,int(v),*rest)
        else:
            assess(t,k,int(v))
