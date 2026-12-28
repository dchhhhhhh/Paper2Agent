"""Independent input ordering, per-update schedule, parent and resume checks."""
import argparse
import hashlib
import math
from pathlib import Path
import struct

import numpy as np

from . import budget
from .score import CODE,HERE,ROOT,read,sha
from ..pairs import need

DECAY={"short":4,"long":12}
TOTAL=12*782
POLICY=HERE/"LENGTH.md"


def signature(root,arm):
    parent=root/"horizon/flat"
    spec=read(parent/"study.json")
    data=read(parent/"freeze.json")
    need(arm in DECAY and spec["arm"]=="flat" and data["epoch"]==48
         and data["teacher_unchanged"] is True and data["study"]==sha(parent/"study.json")
         and spec["test_used_for_selection"] is False and spec["runner"]==sha(CODE/"budget_run.py")
         and data["checkpoint"]==read(parent/"progress.json")["sha256"]
         and spec["teacher"]==read(root/"finished.json")["teacher"],"Unverified parent")
    return dict(arm=arm,decay_epochs=DECAY[arm],policy=sha(POLICY),audit=sha(__file__),
                runner=sha(HERE/"length_run.py"),batch=sha(ROOT/"dkd_cpu.py"),common=sha(CODE/"common.py"),
                parent=sha(parent/"freeze.json"),teacher=spec["teacher"],start_student=data["raw_snapshot"],
                start_average=data["ema_snapshot"],momentum=data["momentum"],rng=data["rng"],
                start_epoch=48,end_epoch=60,total_updates=TOTAL,test_used_for_selection=False)


def schedule(arm,epoch):
    need(arm in DECAY and 49<=epoch<=60,"Wrong schedule")
    length=782*DECAY[arm]
    remaining=(61-epoch)*782
    chain=b""
    rates=[]
    for j in range(782):
        left=remaining-j
        value=.05 if left>length else .05*left/length
        rates.append(value)
        chain=hashlib.sha256(chain+struct.pack("<Qd",8,value)).digest()
    return rates[0],rates[-1],chain.hex()


def verify(root,arm):
    path=root/"length"/arm
    sig=signature(root,arm)
    need(sig==read(path/"study.json"),"Changed training or parent")
    final=read(path/"freeze.json")
    p=read(path/"progress.json")
    need(final["epoch"]==p["epoch"]==60 and final["updates"]==p["updates"]==TOTAL and
         final["checkpoint"]==p["sha256"] and final["teacher_unchanged"] is True and
         final["study"]==sha(path/"study.json") and final["partial"]==dict(inputs="",schedule="",loss_sum=0.,samples=0,hits=0)
         and final["ema_steps"]==59*782 and 0<final["seconds"]==p["seconds"]<math.inf
         and p["samples"]==50000 and p["lr"]==schedule(arm,60)[1] and final["first"]["lr"]==.05
         and len(final["epochs"])==12 and final["momentum"]!=sig["momentum"] and
         final["raw_snapshot"]["parameters"]!=sig["start_student"]["parameters"] and
         all(len(bytes.fromhex(final[k]))==32 for k in ("raw","rng","momentum","checkpoint")),
         "Incomplete training")
    seed=read(root/"study.json")["seed"]
    for e,r in enumerate(final["epochs"],49):
        permutation=np.random.default_rng([seed,e,0]).permutation(50000)
        need(r["epoch"]==e and r["samples"]==50000 and r["batches"]==782 and r["updates"]==(e-48)*782
             and 0<=r["train_top1_percent"]<=100 and math.isfinite(r["train_loss"])
             and len(bytes.fromhex(r["inputs"]))==32 and r["order"]==hashlib.sha256(permutation.astype("<i8").tobytes()).hexdigest()
             and (r["lr_first"],r["lr_last"],r["lr_digest"])==schedule(arm,e),"Wrong epoch or update")
    return final


def contrast(a,b):
    need(a["rng"]==b["rng"] and a["first"]==b["first"] and a["raw_snapshot"]["parameters"]!=b["raw_snapshot"]["parameters"]
         and len(a["epochs"])==len(b["epochs"])==12 and all((x["inputs"],x["order"])==(y["inputs"],y["order"])
         for x,y in zip(a["epochs"],b["epochs"],strict=True)), "Unmatched inputs or initial state")


def training(root):
    budget.matched_runs(root,end=48)
    a,b=[verify(root,arm) for arm in DECAY]
    contrast(a,b)
    return a,b


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root",type=Path,default=HERE)
    parser.add_argument("--arm",choices=tuple(DECAY))
    a=parser.parse_args()
    data=[verify(a.root,a.arm)] if a.arm else training(a.root)
    print("Verified epoch 60",[(r["updates"],r["seconds"]) for r in data])
