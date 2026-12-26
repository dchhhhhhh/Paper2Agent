"""Recheck each zero-coordinate vote and its effect on the four archived tasks."""
import argparse
import gzip
import json
from pathlib import Path

from . import sweep_cli as older
from .transfer.score import ROOT, read, require, sha
from .transfer.zero_score import audit, combine

EXTRA = older.HERE / "diagnosis-v5/delta.json.gz"
KEYS = ("zero_diagnosis", "zero_support")


def prior(name, old):
    doc = older.before(name)
    doc["sources"].update(old["sources"])
    for row, addition in zip(doc["revisions"], old["revisions"], strict=True):
        row.update(addition)
    return doc


def collect(directory, baseline):
    updated = {}
    for name, previous in baseline.items():
        now = read(directory / (name + ".json"))
        require(now["version"] == 5, "Expected --zeros reports")
        now["version"] = 4
        files = {k: now["sources"].pop(k) for k in KEYS}
        rows = [item.pop("zeros") for item in now["revisions"]]
        require(now == prior(name, previous), "Different source, measurement or permission")
        updated[name] = dict(permit=now["original_permit"], sources=files, revisions=rows)
    return updated


def verify(doc, baseline):
    require(doc.keys() == baseline.keys(), "Missing prior runs")
    files = {k: sha(ROOT / "paperflow/quality" / (k+".py")) for k in KEYS}
    for name, previous in baseline.items():
        package = doc[name]
        old = prior(name, previous)
        require(package["sources"] == files and package["permit"] == old["original_permit"]
                and old["training_authorized_by_this_check"] is False, "Source or permit mismatch")
        for item, extra in zip(old["revisions"], package["revisions"], strict=True):
            scan = extra["scan"]
            h = item["sweep"]
            conditions = item["conditions"]
            names = conditions[0]["names"]
            require(all(x["names"] == names and x["precision_ok"] is True for x in conditions),
                    "Missing measurements")
            audit(scan, old["inputs"], len(names))
            if not h["found"]:
                for a, b in zip(h["observations"], scan["conditions"], strict=True):
                    require(a["center"] == b["center"] and a["seed"] == b["seed"], "New objective")
            outcome = combine(h["status"], h["found"], scan, True)
            expected = [names[i] for i in outcome["found"] or []]
            require(extra == dict(**outcome, tensors=expected, scan=scan), "New inference differs")
            print(name, item["revision"], h["status"], "->", extra["status"], scan["status"],
                  "candidates", [len(x["leads"]) for x in scan["conditions"]],
                  scan["probes"], "probes", scan["forwards"], "forwards")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--compare", type=Path)
    parser.add_argument("--export", type=Path)
    args = parser.parse_args()
    if args.export and not args.compare:
        parser.error("An export needs fresh reports")
    archive = json.loads(gzip.decompress(older.ARCHIVED.read_bytes()))
    older.verify(archive)
    if args.compare:
        package = collect(args.compare, archive)
    else:
        package = json.loads(gzip.decompress(EXTRA.read_bytes()))
    verify(package, archive)
    if args.export:
        blob = json.dumps(package, ensure_ascii=False, allow_nan=False).encode("utf8")
        args.export.parent.mkdir(exist_ok=True, parents=True)
        with args.export.open("xb") as f:
            f.write(gzip.compress(blob, mtime=0))
    elif args.compare:
        require(package == json.loads(gzip.decompress(EXTRA.read_bytes())), "Rerun mismatch")
