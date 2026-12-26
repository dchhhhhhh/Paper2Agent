"""Repeat the width verifier self-checks. Only hash-allowlisted, reviewed code runs."""
import argparse
import hashlib
from pathlib import Path
from collections import Counter

from verification_trial import verdict
from paperflow.catalog import PROFILES, read, sha
from paperflow.operators import lower
from paperflow.validation import module_from
from paperflow.generation import REPLAY
from paperflow.quality.reviewed import HERE, COVERAGE, approved_verifier
from paperflow.training import save, check
from evidence.accuracy.paths.cases import cases

FAILED = "13afd61139638f88bb3efd982c73c184a716c0685422f7b7143ce148d48e86ae"


def registry():
    path, approved, _ = approved_verifier(128)
    check(approved_verifier(256)[0] == path, "Unexpected 256 code")
    return [(HERE/"probe/verifier.py",FAILED), (path,approved)]


def run():
    import torch
    torch.set_num_threads(1)
    p = PROFILES["itransformer"]
    result = []
    corpus = {e.key:e.programs for e in cases(p)}
    check(corpus["original"] == read(REPLAY/"itransformer.json")["programs"], "Control changed")
    for path, pin in registry():
        check(sha(path) == pin == read(path.with_name("freeze.json"))["artifact"],"Unreviewed verifier")
        checker = module_from(path.read_bytes(),"_reviewed_checker")
        for width in (32,128,256):
            cfg = dict(read(p.api)["config"], d_model=width,d_ff=2*width)
            for key in ("original","axes","masked","doubled-branch-2","doubled-branch-5","inverse-pair-0x1","commute-2"):
                source = lower(p,corpus[key])
                factory = module_from(source,"_subject").Forecaster
                rows = checker.verify(factory, cfg.copy())
                names = [x["check"] for x in rows]
                complete = set(names) == COVERAGE and len(names) == len(COVERAGE)
                result.append(dict(stage=path.parent.name,pin=pin, width=width, case=key,
                                   model=hashlib.sha256(source.encode()).hexdigest(), verdict=verdict(rows),
                                   admitted=complete and verdict(rows)=="passed" and path.parent.name=="second",
                                   rows=rows))
    return result


def validate(rows):
    registry_by_name = {f.parent.name:pin for f,pin in registry()}
    keys = set()
    for r in rows:
        key = r["stage"],r["width"],r["case"]
        check(key not in keys and registry_by_name[r["stage"]] == r["pin"],"Duplicate/unapproved trial")
        keys.add(key)
        names = [entry["check"] for entry in r["rows"]]
        complete = set(names) == COVERAGE and len(names) == len(COVERAGE)
        check(r["verdict"] == verdict(r["rows"]) and
              r["admitted"] == (complete and r["verdict"]=="passed" and r["stage"]=="second"),"Decision changed")
    check(keys == {(name,w,case) for name in registry_by_name for w in (32,128,256)
                   for case in ("original","axes","masked","doubled-branch-2","doubled-branch-5",
                                "inverse-pair-0x1","commute-2")}, "Incomplete replay")
    return Counter((r["stage"],r["case"],r["verdict"]) for r in rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output",type=Path)
    args = parser.parse_args()
    results = run()
    print(validate(results))
    if args.output:
        save(args.output,results)
    else:
        check(results == read(HERE/"observations.json"), "Independent replay differs")
