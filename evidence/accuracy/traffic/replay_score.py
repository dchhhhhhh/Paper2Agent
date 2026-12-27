"""Verify the admission/training runtime and the original validation-only pairing."""
import argparse
import math
from pathlib import Path

from . import last_four_score as registered
from .score import CODE,HERE,sha,read,need


def runtime(root,complete):
    fork=read(root/"fork.json")
    study=read(root/"shared/study.json")
    info=read(root/"thread-check.json")
    detail=info.pop("diagnostic")
    need(info==dict(parent=sha(root/"fork.json"),run=sha(HERE/"replay_fork.py"),
                    gate=sha(CODE/"width_gate.py"),configured=4,after_gate=1,training=4)
         and study["checks"]==info["gate"] and study["config"]["threads"]==4
         and fork["hashes"]==registered.pins(),"Unverified runtime or training program")
    a,b=detail["first"],detail["restored"]
    need(a["threads"]==1 and b["threads"]==4 and a["steps"]==b["steps"]==2269
         and all(a[k]==b[k] for k in ("inputs","generator","rng")) and len(a["inputs"])==2
         and all(len(bytes.fromhex(k))==32 for k in a["inputs"]+[a["generator"],a["rng"]])
         and all(0<=s["loss"]<math.inf for s in (a,b)) and detail["repeat_exact"] is True
         and 0<=detail["changed"]<=detail["tensors"]==28
         and 0<=detail["max_abs_difference"]<math.inf
         and bool(detail["changed"])==(detail["max_abs_difference"]>0),"Unmatched fork diagnostic")
    if complete:
        for name in ("late","flat"):
            need(read(root/(name+"-runtime.json"))==info,"Different runtime on paired schedules")
            start=read(root/name/"freeze.json")["history"][0]["proof"]
            need(start["first"]==b["loss"] and start["gen0"]==fork["generator"]
                 and start["rng0"]==fork["rng"],"Different initial state or first loss")
    return detail


def verify(root,one,diagnostic=False):
    diff=runtime(root,not diagnostic)
    print("One versus four threads",diff["first"]["loss"],diff["restored"]["loss"],
          diff["changed"],diff["tensors"],diff["max_abs_difference"])
    if not diagnostic:
        report=registered.audit(root,one)
        need(report==read(root/"comparison.json"),"Different comparison")
        print(report["paired"]["ema"],report["attribution"]["components"])


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root",type=Path,default=registered.ARCHIVE)
    parser.add_argument("--single",type=Path,default=registered.OUT)
    parser.add_argument("--diagnostic-only",action="store_true")
    args=parser.parse_args()
    verify(args.root,args.single,args.diagnostic_only)
