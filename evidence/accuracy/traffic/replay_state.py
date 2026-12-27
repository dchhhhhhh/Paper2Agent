"""Check model, Adam, parameter average, data permutation and dropout state at epoch ten."""
import argparse
from hashlib import sha256
import json
from pathlib import Path

from ..pairs import need
from .last_four_score import ARCHIVE,OUT,FOLDER,sha,read


def components(folder):
    from paperflow.quality import common
    state=common.recover(folder,read(folder/"study.json"))
    need(state["updates"]==state["avg"]["steps"]==3780 and state["avg"]["decay"]==.99,
         "Different training length or average")
    def fingerprint(x):
        return sha256(x.contiguous().numpy().tobytes()).hexdigest()
    def tensors(values):
        return {key:dict(shape=list(t.shape),dtype=str(t.dtype),digest=fingerprint(t))
                for key,t in values.items()}
    adam=state["opt"]["state"]
    need(list(adam)==list(range(28)) and all(s["step"].item()==3780 for s in adam.values()),
         "Adam step mismatch")
    return dict(raw=tensors(state["model"]),ema=tensors(state["avg"]["model"]),
                rng=fingerprint(state["rng"]),generator=fingerprint(state["generator"]),
                adam=[tensors(adam[i]) for i in range(28)],
                groups=sha256(json.dumps(state["opt"]["param_groups"],sort_keys=True).encode()).hexdigest())


def linked(root,one):
    a=one/FOLDER
    b=root/"late"
    previous=read(a/"progress.json")
    resumed=read(b/"progress.json")
    need(previous["best"]==read(a/"frozen.json")["best"] and
         read(b/"freeze.json")["checkpoint"]==resumed["sha256"] and
         previous["updates"]==resumed["updates"]==3780 and previous["epoch"]==resumed["epoch"]==10,
         "Wrong final checkpoints")
    return dict(reference=previous["sha256"],restored=resumed["sha256"],fork=sha(root/"fork.json"))


def check(record,root,one):
    need(record["origin"]==linked(root,one) and record["program"]==sha(__file__),
         "Different evidence or comparison")
    state=record["original"]
    need(state==record["replay"],"Original and replay states differ")
    need(len(state["raw"])==len(state["ema"])==len(state["adam"])==28 and
         state["raw"].keys()==state["ema"].keys() and
         all(len(bytes.fromhex(state[k]))==32 for k in ("rng","generator","groups")),
         "Incomplete checkpoint")
    for (key,value),moments in zip(state["raw"].items(),state["adam"],strict=True):
        average=state["ema"][key]
        need(set(moments)=={"step","exp_avg","exp_avg_sq"} and moments["step"]["shape"]==[]
             and value["shape"]==average["shape"]==moments["exp_avg"]["shape"]==moments["exp_avg_sq"]["shape"]
             and all(x["dtype"]=="torch.float32" and len(bytes.fromhex(x["digest"]))==32
                     for x in (value,average,*moments.values())),"Wrong parameter or Adam state")


def run(root=ARCHIVE,one=OUT,*,rebuild=False,write=False):
    file=root/"training-state.json"
    if rebuild:
        data=dict(origin=linked(root,one),program=sha(__file__),
                  original=components(one/FOLDER),replay=components(root/"late"))
        check(data,root,one)
        if write and not file.exists():
            with file.open("x",encoding="utf8",newline="\n") as f:
                json.dump(data,f,allow_nan=False,separators=(",",":"))
                f.write("\n")
        need(data==read(file),"Stored trajectory differs")
    check(read(file),root,one)
    print("Epoch 10 matches the saved run: 28 parameters, 28 EMA, 28 Adam states and both RNGs")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root",type=Path,default=ARCHIVE)
    p.add_argument("--single",type=Path,default=OUT)
    p.add_argument("--from-weights",action="store_true")
    p.add_argument("--write",action="store_true")
    a=p.parse_args()
    if a.write and not a.from_weights:
        p.error("Build a new record only from the original state files")
    run(a.root,a.single,rebuild=a.from_weights,write=a.write)
