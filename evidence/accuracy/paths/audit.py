"""Recount the same 46 graphs, including holds, and audit arithmetic without training."""
from collections import Counter
import hashlib
import json
from pathlib import Path

from paperflow.catalog import PROFILES, read
from paperflow.differential import conclusion
from paperflow.operators import lower
from paperflow.store import signature
from .cases import cases

HERE = Path(__file__).parent


def require(ok, detail):
    if not ok:
        raise ValueError(detail)


def split_key(row):
    if row["family"] in ("normal", "constant", "equivalent"):
        return "control"
    if row["key"].startswith("input-swap-"):
        return "permutation"
    return row["family"]


def digest(p,g):
    return hashlib.sha256(lower(p,g).encode("utf8")).hexdigest()


def audit(rows):
    expected = [(p,c) for p in PROFILES.values() for c in cases(p)]
    require(len(rows) == len(expected) == len(set(r["graph"] for r in rows)), "Unequal corpus")
    counts = {}
    for (p,case),r in zip(expected,rows,strict=True):
        label = (p.key,case.key)
        require(label == (r["profile"],r["key"]) and r["target"] == case.target and r["family"] == case.family
                and r["graph"] == signature(case.programs) and r["model"] == digest(p,case.programs),label)
        require(r["proof"] == conclusion(r["trials"]), "Bad derivative status")
        for d in ("old","new","final"):
            require(r[d] in ("pass","repair","hold"),"Unknown action")
        if r["old"]=="pass":
            require(set(r["independent"].values()) == set(r["control"].values()) == {"passed"} and
                    set(r["independent"]) == {k for _,_,keys in p.topics for k in keys.split()} and
                    len(r["control"]) == (8 if p.key=="itransformer" else 3), label)
        if r["new"]=="pass":
            require(r["old"]=="pass" and r["proof"]["status"]=="passed", label)
        require(bool(r["repairs"]) == (r["new"]=="repair") and
                bool(r.get("approved")) == (r["final"]=="pass"),label)
        if r["repairs"]:
            patch, = r["repairs"]
            require(patch["changed"] == [case.target] and case.target in patch["parts"] and
                    patch["decision"] == r["final"] == "pass" and patch["gradient"] == "passed" and
                    patch["model"] == digest(p,cases(p)[0].programs),label)
        else:
            require(r["new"] == r["final"],label)
        group = counts.setdefault(split_key(r),Counter())
        group.update(["n","old_"+r["old"],"new_"+r["new"],"final_"+r["final"]])
    return counts


def transport(data):
    expected = {(x["key"],s) for x in read(HERE/"evaluation.json") if split_key(x)=="permutation"
                for s in (541,3107,6488)}
    require(len(data)==len(expected) and {(r["key"],r["seed"]) for r in data}==expected,
            "Unmatched transport checks")
    for r in data:
        require(r["transported_layers"]==2 and r["same_weight_max_abs"]>0.01 and
                0 <= r["transported_max_abs"] < 1e-12 and 0 <= r["input_derivative_max_abs"] < 1e-12,
                "Projection transformation did not preserve outputs and derivatives")
    return len(data)


if __name__=="__main__":
    print(json.dumps(audit(read(HERE/"evaluation.json")), indent=2))
    print("Relabeled inputs",transport(read(HERE/"relabel.json")))
