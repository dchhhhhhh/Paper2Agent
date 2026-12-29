"""Exact-file check for a single 60-epoch student from the registered CPU checkpoints.

No model loading, no pickle or NumPy import. Different training runs can be
scientifically valid even when their exact files differ.
"""
from __future__ import annotations

import argparse
from pathlib import Path

from paperflow.catalog import read, sha

HERE=Path(__file__).resolve().parent
STAGES=("budget/flat","horizon/plateau","horizon/flat")


def need(ok, item):
    if not ok:
        raise ValueError("文件与本次冻结对照不一致或缺失，无法确认逐字节重现。请核对 "+item)


def reference(arm):
    need(arm in ("short","long"), "arm")
    subset="length/"+arm
    path=HERE/subset
    plan=read(path/"evaluation/plan.json")
    frozen=read(HERE/"length/lock.json")
    paired=read(HERE/"length/paired.json")
    need(plan["arm"]==arm and plan["epoch"]==60 and paired["lock"]==sha(HERE/"length/lock.json"),
         "lock.json")
    items={n+"/freeze.json":sha(HERE/n/"freeze.json") for n in (*STAGES,subset)}
    info=read(path/"evaluation/student/fingerprints.json")
    ticket=dict(arm=arm,epoch=60,prefix=[items[n+"/freeze.json"] for n in STAGES],
                source=items[subset+"/freeze.json"],fit=sha(path/"evaluation/plan.json"),
                step=frozen["steps"][arm],plans={},test=plan["test"])
    need(plan["source"]==ticket["source"] and plan["adjustment"]["selected"]["size"]==ticket["step"]
         and plan["features"]==sha(path/"evaluation/student/fingerprints.json"),"plan.json")
    name=subset+"/evaluation/"
    items[name+"plan.json"]=ticket["fit"]
    items[name+"student/fingerprints.json"]=plan["features"]
    for filename in ("features","scores"):
        items[name+"student/"+filename+".npy"]=info["files"][filename]
    for k in ("A","L"):
        root=name+k+"/"
        stamp=sha(HERE/root/"plan.json")
        details=read(HERE/root/"plan.json")
        results=read(HERE/root/"verified.json")
        key=arm+"."+k
        need(stamp==frozen["plans"][2*int(arm=="long")+int(k=="L")]
             and details["parent"]==ticket["fit"] and results["plan"]==stamp
             and details["arms"][k]["snapshot"]==plan["models"][k]
             and paired["verified"][key]==sha(HERE/root/"verified.json"),root)
        ticket["plans"][k]=stamp
        items[root+"plan.json"]=stamp
        items[root+"verified.json"]=paired["verified"][key]
        items[root+k+".pt"]=details["arms"][k]["weight"]
        items[root+k+"-logits.npy"]=results["original"]["logits_sha256"]
        items[root+"flip/"+k+"-flipped.npy"]=results["two_views"]["flipped_sha256"]
        for mark,variant,sub in (("","original",""),("2","two_views","flip/")):
            score=results[variant]
            classes=root+sub+k+"-classes.npy"
            need(score["top1"]==paired["top1"][key+mark] and score["count"]==score["replay_rows"]==10000
                 and sha(HERE/classes)==score["classes_sha256"],classes)
            items[classes]=score["classes_sha256"]
    return ticket,items


def check(root,arm):
    ticket,items=reference(arm)
    root=root.resolve(strict=True)
    for name,digest in [("length/"+arm+"/delivery.json",None),*items.items()]:
        p=root/name
        need(p.resolve()==p and not p.is_symlink() and p.is_file(),name)
        if digest is None:
            need(p.stat().st_size<10000 and read(p)==ticket,name)
        else:
            need(sha(p)==digest,name)
    return len(items)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root",type=Path,required=True)
    parser.add_argument("--arm",choices=("short","long"),required=True)
    args=parser.parse_args()
    print("交付单与",check(args.root,args.arm),"个对照文件一致")
