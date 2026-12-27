"""Review only the extra read-only evidence and bind it to the unchanged V5 reports."""
from __future__ import annotations

import argparse
import gzip
import json
from pathlib import Path

from . import zeros_cli as prior
from .transfer import retrace_score, zero_score
from .transfer.score import ROOT, read, require, sha

HERE = prior.SUMMARY.parent.parent/"diagnosis-v6"
KEYS = ("retrace_diagnosis","retrace")


def load(path):
    return json.loads(gzip.decompress(path.read_bytes()))


def checked_parents():
    earlier = load(prior.older.ARCHIVED)
    prior.older.verify(earlier)
    delta = load(prior.EXTRA)
    require(prior.verify(delta,earlier)==read(prior.SUMMARY)["tasks"],"Previous diagnosis mismatch")
    parents = {}
    for name, old in earlier.items():
        doc = prior.prior(name,old)
        doc["version"] = 5
        doc["sources"].update(delta[name]["sources"])
        for entry,prev in zip(doc["revisions"],delta[name]["revisions"],strict=True):
            entry["zeros"] = prev
        parents[name] = doc
    return parents


def collect(folder,parents):
    output = {}
    for name,old in parents.items():
        doc = read(folder/(name+".json"))
        require(doc["version"]==6,"Expected --retrace")
        doc["version"] = 5
        sources = {k:doc["sources"].pop(k) for k in KEYS}
        revisions = [item.pop("retrace") for item in doc["revisions"]]
        require(doc==old,"Previous observations or permit changed")
        output[name] = dict(sources=sources,permit=doc["original_permit"],revisions=revisions)
    return output


def verify(batch,parents):
    pins = {key:sha(ROOT/"paperflow/quality"/(key+".py")) for key in KEYS}
    require(batch.keys()==parents.keys(),"Missing task")
    results = {}
    for name, base in parents.items():
        rows = results[name] = []
        now = batch[name]
        require(now["sources"]==pins and now["permit"]==base["original_permit"] and
                base["training_authorized_by_this_check"] is False,"Unrelated diagnostic")
        for old,new in zip(base["revisions"],now["revisions"],strict=True):
            prior_result = old["zeros"]
            scan = new["scan"]
            conditions = prior_result["scan"]["conditions"]
            names = old["conditions"][0]["names"]
            trace_input = dict(input=dict(n=len(names)),conditions=[
                dict(seed=item["seed"],evidence=dict(center=item["center"])) for item in conditions])
            cost = retrace_score.audit(scan,trace_input)
            outcome = zero_score.combine(prior_result["status"],prior_result["found"],scan,True)
            expected = [names[i] for i in outcome["found"] or []]
            require(new==dict(**outcome,tensors=expected,scan=scan),"Changed diagnosis")
            info = dict(revision=old["revision"],prior=prior_result["status"],after=new["status"],
                        scan=scan["status"],confirmed=len(scan["coordinates"] or []),calls=cost,
                        leads=[len(x.get("candidates",[])) for x in scan["conditions"]])
            rows.append(info)
            print(name,info)
    return results


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--compare",type=Path)
    parser.add_argument("--export",type=Path)
    args=parser.parse_args()
    if args.export and not args.compare:
        parser.error("Export requires the full rerun")
    parent = checked_parents()
    bundle = collect(args.compare,parent) if args.compare else load(HERE/"delta.json.gz")
    results = verify(bundle,parent)
    location = args.export or HERE
    path = location/"delta.json.gz"
    if args.export:
        location.mkdir(exist_ok=True,parents=True)
        encoded = json.dumps(bundle,ensure_ascii=False,allow_nan=False,separators=(",",":")).encode()
        with path.with_suffix("").open("xb") as f:
            f.write(encoded)
        with path.open("xb") as f:
            f.write(gzip.compress(encoded,mtime=0))
    summary = dict(prior=sha(prior.EXTRA),current=sha(path),tasks=results)
    if args.export:
        with (location/"summary.json").open("x",encoding="utf8",newline="\n") as f:
            json.dump(summary,f,indent=2,allow_nan=False)
            f.write("\n")
    else:
        require(load(path)==bundle and read(location/"summary.json")==summary,"New evidence differs")
