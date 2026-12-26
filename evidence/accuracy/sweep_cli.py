"""Verify report v4 against the original four real tasks. No need for training data."""
from __future__ import annotations

import argparse
from collections import Counter
import gzip
import json
from pathlib import Path

from .local_check import FILES, HERE, NOTES, check, supplemental
from .transfer.aligned_score import check_arm
from .transfer.score import ROOT, require, read, sha
from .transfer.sweep_score import probe


ARCHIVED = HERE/"diagnosis-v4/delta.json.gz"
KEYS = ("alignment","sweep","sweep_diagnosis")


def extract(folder):
    package = {}
    for task in FILES:
        data = read(folder/(task+".json"))
        suffix = {k:data["sources"].pop(k) for k in KEYS}
        delta = [{k:v.pop(k) for k in KEYS[:2]} for v in data["revisions"]]
        require(data==before(task),"Changed earlier implementation, checks or permit")
        package[task] = dict(sources=suffix, permit=data["original_permit"], revisions=delta)
    return package


def before(task):
    doc = read(HERE/"diagnosis-v2"/(task+".json"))
    known = read(NOTES)[task]
    fallback = read(HERE/"diagnosis-v3/supplement.json")[task]
    doc.update(version=4)
    doc["sources"].update(known["changes"],**fallback["sources"])
    for item,older,previous in zip(doc["revisions"],known["revisions"],fallback["supplement"],strict=True):
        item.update(isolation=older["local"], prior_evidence=older["previous"], supplement=previous)
    return doc


def verify(package):
    require(set(package)==set(FILES),"Need all four prior jobs")
    legacy=read(NOTES)
    check(legacy)
    supplemental(legacy)
    for task in FILES:
        report = before(task)
        item = package[task]
        require(item["permit"]==report["original_permit"] and
                item["sources"]=={k:sha(ROOT/"paperflow/quality"/(k+".py")) for k in KEYS},
                "Different sources or permit")
        for row,extra in zip(report["revisions"],item["revisions"],strict=True):
            conditions = row["conditions"]
            names = conditions[0]["names"]
            base = row["supplement"]
            g,h = extra["alignment"],extra["sweep"]
            stripped = {k:base[k] for k in ("status","found")}
            result,_,_ = check_arm(dict(conditions=conditions,G=g,isolated=row["isolation"],supplement=base,
                                        input=dict(n=len(names),seeds=report["inputs"])),stripped,"G")
            require(h["training_authorized"] is False and g["tensors"]==[names[k] for k in result["found"] or []],
                    "Invalid promotion")
            cost = Counter(probes=0,undecided=0,forwards=0)
            leads = set()
            require([o["seed"] for o in h["observations"]]==([] if result["found"] else report["inputs"]),
                    "Unexpected activation")
            for obs in h["observations"]:
                require(len(obs["first"])==len(names),"Missing tensors")
                cost["forwards"]+=3
                for j,z in enumerate(obs["first"]):
                    if probe(z,j,obs["seed"],obs["center"],0,cost)=="failed":
                        leads.add(j)
            # These historical cases have either no new lead or more than four involved tensors.
            require(all(not x["repeat"] for x in h["observations"]) and (not leads or len(leads)>4),
                    "Unexpected repeat in the historical sample")
            require(h["leads"]==sorted(leads) and all(h[k]==cost[k] for k in cost) and
                    (not leads or result["status"]=="failed") and h["status"]==result["status"] and
                    h["found"]==result["found"] and h["tensors"]==g["tensors"],"Historical conclusion changed")
            print(task,row["revision"],h["status"],len(leads),"leads",h["probes"],"probes",h["forwards"],"forwards")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--compare",type=Path)
    p.add_argument("--export",type=Path)
    args=p.parse_args()
    if args.export and not args.compare:
        p.error("Provide a new set of reports")
    payload = extract(args.compare) if args.compare else json.loads(gzip.decompress(ARCHIVED.read_bytes()))
    verify(payload)
    if args.export:
        packed=gzip.compress(json.dumps(payload,ensure_ascii=False,allow_nan=False).encode("utf-8"),mtime=0)
        args.export.parent.mkdir(parents=True,exist_ok=True)
        with args.export.open("xb") as file:
            file.write(packed)
    elif args.compare:
        require(payload==json.loads(gzip.decompress(ARCHIVED.read_bytes())),"Different diagnostic output")
