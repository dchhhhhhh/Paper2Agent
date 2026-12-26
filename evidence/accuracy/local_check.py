"""Check that optional fresh directions on the four real tasks kept the previous evidence intact."""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from .transfer.challenge_score import walk, group_d
from .transfer.score import ROOT, require, read, sha

HERE = Path(__file__).parent
FILES = {"traffic-reconnect": HERE/"paths-v2/traffic", "dkd-reconnect": HERE/"paths-v2/dkd",
         "traffic-repair": HERE.parent/"p0_live/itransformer", "dkd-recovery": HERE.parent/"p0_live/dkd"}
NOTES = HERE/"diagnosis-v2/local.json"


def extract(folder):
    doc = {}
    for name in FILES:
        old = HERE/"diagnosis-v2"/(name+".json")
        full = read(folder/(name+".json"))
        require(full.pop("version") == 2, "Wrong CLI version")
        full["version"] = 1
        changes = {k: full["sources"].pop(k) for k in ("isolation", "local")}
        revisions = [dict(local=r.pop("isolation"), previous=r.pop("prior_evidence")) for r in full["revisions"]]
        require(full == read(old), "CLI replay differed from the original raw data")
        doc[name] = dict(source=sha(old), changes=changes, revisions=revisions)
    return doc


def supplemental(archived, folder=None):
    """On the four original runs no isolate verdict was ambiguous. Nothing should be escalated."""
    new = read(HERE/"diagnosis-v3/supplement.json")
    require(set(new)==set(FILES), "Missing supplementary runs")
    for name,src in FILES.items():
        data = new[name]
        require(data["revision"] == sha(src/"permit.json") and data["sources"] == {
            "supplement":sha(ROOT/"paperflow/quality/local_support.py"),
            "integration":sha(ROOT/"paperflow/quality/weak_diagnosis.py")}, "Different fallback")
        for row,entry in zip(archived[name]["revisions"], data["supplement"], strict=True):
            old = row["local"]
            require(old["status"] in ("passed","failed") and entry==dict(
                status=old["status"], source_status=old["status"], checks=[], extra=0,
                found=old["found"], tensors=old["tensors"], training_authorized=False),
                "Previously clear decision changed")
        if folder:
            current = read(folder/(name+".json"))
            expected = read(HERE/"diagnosis-v2"/(name+".json"))
            expected.update(version=3)
            expected["sources"].update(archived[name]["changes"], **data["sources"])
            for i,row in enumerate(expected["revisions"]):
                stored = archived[name]["revisions"][i]
                row.update(isolation=stored["local"],prior_evidence=stored["previous"],
                           supplement=data["supplement"][i])
            require(current == expected,"CLI v3 did not preserve the prior evidence")


def check(doc):
    require(set(doc) == set(FILES), "Expected four historical tasks")
    for name, path in FILES.items():
        info = doc[name]
        old = HERE/"diagnosis-v2"/(name+".json")
        first = read(old)
        require(first["training_authorized_by_this_check"] is False and info["source"] == sha(old) and
                first["task"] == name and first["original_permit"] == sha(path/"permit.json") and
                info["changes"] == dict(isolation=sha(ROOT/"paperflow/quality/isolate.py"),
                                        local=sha(ROOT/"paperflow/quality/local_diagnosis.py")), "Task lineage")
        for i, (initial, now) in enumerate(zip(first["revisions"], info["revisions"], strict=True)):
            r = now["local"]
            prior = now["previous"]
            proof = path/f"r{i}.checks.json"
            raw = read(proof)
            descriptor = path/f"r{i}.source.json"
            require(initial["revision"] == i and initial["source"] == sha(descriptor)
                    and initial["model"] == raw["model_sha256"] == read(descriptor)["model_sha256"]
                    and (not (path/f"r{i}.py").exists() or initial["model"] == sha(path/f"r{i}.py"))
                    and prior == dict(artifact=proof.name, digest=sha(proof), mechanisms=raw["confirmed"],
                                      edges=(raw.get("gradient_check") or {}).get("matched", [])) and
                    initial["earlier_gate"] == raw["decision"], "Wrong revision or evidence")
            rows = initial["conditions"]
            names = rows[0]["names"]
            require(len(rows) == 2 and rows[1]["names"] == names and len(set(names)) == len(names)
                    and [z["seed"] for z in rows] == [3080779, 3209441], "Bad input")
            locations = set()
            for obs in rows:
                require(obs["precision_ok"] and len(obs["precision_gaps"]) == 9 and
                        all(0 <= v < 5.e-4 and math.isfinite(v) for v in obs["precision_gaps"]), "Precision flag")
                for k in "CD":
                    status, found = walk(obs[k], len(names), obs["seed"], k)
                    require(status == initial["status"] == r["status"], "Unexpected change to full-model vote")
                    locations.update(found or [])
            candidates = sorted(locations) if len(locations) <= 4 else []
            require(r["candidates"] == candidates and r["suspects"] == [names[k] for k in candidates],
                    "Candidates differ")
            tests = 0
            require([h["seed"] for h in r["checks"]] == (first["inputs"] if candidates else []), "Missing check")
            confirmed = bool(candidates)
            for h in r["checks"]:
                rest = sorted(set(range(len(names)))-locations)
                groups = [[k] for k in candidates] + ([rest] if rest else [])
                for g, m in zip(groups, h["measurements"], strict=True):
                    require(m["indices"] == g, "Different intervention")
                    vote = group_d(m, h["seed"]+819191)
                    tests += len(m["tests"])
                    confirmed = confirmed and vote == ("passed" if g == rest else "failed")
            require(r["extra"] == tests and r["found"] == (candidates if confirmed else None)
                    and r["tensors"] == ([names[k] for k in candidates] if confirmed else []), "Invalid localization")
            print(name, i, r["status"], r["tensors"], "earlier", prior["mechanisms"], prior["edges"])


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--compare", type=Path, help="Folder of fresh CLI outputs")
    ap.add_argument("--supplement", type=Path, help="Folder of four fresh --supplement outputs")
    ap.add_argument("--export", type=Path, help="Create a new supplement, only after byte-pinned comparison")
    args = ap.parse_args()
    if args.export and not args.compare:
        ap.error("Provide CLI outputs before export")
    record = extract(args.compare) if args.compare else read(NOTES)
    check(record)
    supplemental(record, args.supplement)
    if args.export:
        with args.export.open("x", encoding="utf-8", newline="\n") as stream:
            json.dump(record, stream, indent=2, allow_nan=False)
            stream.write("\n")
    elif args.compare:
        require(record == read(NOTES), "Replayed measurements differ from archive")
