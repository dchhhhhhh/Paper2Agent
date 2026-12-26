"""Generate controlled paired graph variants. Truth is metadata for scoring only."""
from copy import deepcopy
from dataclasses import dataclass

from paperflow.catalog import read
from paperflow.generation import REPLAY
from paperflow.operators import SPACES, inject, insert_edge, lower
from paperflow.store import signature


@dataclass(frozen=True)
class Case:
    key: str
    family: str
    programs: dict
    reference: str
    target: str


def edit(programs, part, step, arg, *ops):
    g=deepcopy(programs)
    g[part]=insert_edge(g[part],step,arg,ops)
    return g


def cuts(programs, part):
    """Traverse typed consumers rather than searching model text for strings.

    Any teachers-only subgraph is constant in the public training contract.
    In these fixtures the only differentiable external sources are student
    logits, attention projections, input tokens and learned module outputs.
    """
    g=programs[part]
    inputs, _, specs, _=SPACES[part]
    eligible={"A":"stop","H":"stop","S":"stop_loss","L":"stop_logits"}
    learn={k:k not in ("teacher_logits","x") for k in inputs}
    types=dict(inputs)
    for i, row in enumerate(g["steps"]+[{"op":"out","args":g["outputs"]}]):
        for j,k in enumerate(row["args"]):
            if types[k] in eligible:
                label="cut" if learn[k] else "constant"
                yield label, f"{part}-{i}-{j}", edit(programs,part,i,j,eligible[types[k]])
        if row["op"] != "out":
            types[f"v{i}"]=specs[row["op"]].result
            learn[f"v{i}"]=row["op"]=="embed" or any(learn[x] for x in row["args"])


def variants(profile):
    normal=read(REPLAY/(profile.key+".json"))["programs"]
    base="original"
    yield Case(base,"normal",normal,base,"")
    for part in normal:
        for family,name,program in cuts(normal,part):
            yield Case(name,family,program,base,part if family=="cut" else "")
    if profile.key=="itransformer":
        yield Case("axes","forward",inject(profile,normal),base,"attention")
        masked=deepcopy(normal)
        masked["attention"]["steps"][0]["op"]="causal"
        yield Case("masked","forward",masked,base,"attention")
        for i,j in ((0,1),(0,2),(1,2)):
            g=deepcopy(normal)
            row=g["attention"]["steps"][0]["args"]
            row[i],row[j]=row[j],row[i]
            yield Case(f"input-swap-{i}-{j}","forward",g,base,"attention")
            yield Case(f"inverse-pair-{i}x{j}","equivalent",edit(normal,"attention",0,i,"swap","swap"),base,"")
        for idx in (2,5):
            g=deepcopy(normal)
            g["block"]["steps"][idx]["args"].reverse()
            yield Case(f"commute-{idx}","equivalent",g,base,"")
            g=deepcopy(normal)
            operands=g["block"]["steps"][idx]["args"]
            operands[0]=operands[1]
            yield Case(f"doubled-branch-{idx}","forward",g,base,"block")
    else:
        for idx in (15,17):
            g=deepcopy(normal)
            g["loss"]["steps"][idx]["args"].reverse()
            yield Case(f"reverse-kl-{idx}","forward",g,base,"loss")
        for idx in (4,11):
            g=deepcopy(normal)
            g["loss"]["steps"][idx]["op"]="maximum"
            yield Case(f"max-{idx}","forward",g,base,"loss")
        g=deepcopy(normal)
        for i in (5,12):
            g["loss"]["steps"][i]["args"].reverse()
        yield Case("paired-permutation","equivalent",g,base,"")
        for i in (0,1):
            yield Case(f"temperature-{i}","forward",
                       edit(normal,"loss",len(normal["loss"]["steps"]),i,"scale"),base,"loss")


def cases(profile):
    result={}
    for row in variants(profile):
        lower(profile,row.programs)
        result.setdefault(signature(row.programs),row)
    return list(result.values())
