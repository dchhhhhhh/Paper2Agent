"""Recheck each zero-coordinate vote and its effect on the four archived tasks."""
import argparse
import gzip
import json
from pathlib import Path

from . import sweep_cli as older
from .transfer.score import ROOT, read, require, sha
from .transfer.zero_score import audit, combine

EXTRA = older.HERE / "diagnosis-v5/delta.json.gz"
SUMMARY = EXTRA.with_name("summary.json")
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
    tasks = {}
    for name, previous in baseline.items():
        tasks[name] = []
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
            tasks[name].append(dict(suspected=len(h["leads"]) if h["observations"] else None,
                                    prior=len(h["found"] or []), confirmed=len(expected),
                                    status=extra["status"], zero=scan["status"],
                                    probes=scan["probes"], forwards=scan["forwards"]))
            print(name, item["revision"], h["status"], "->", extra["status"], scan["status"],
                  "candidates", [len(x["leads"]) for x in scan["conditions"]],
                  scan["probes"], "probes", scan["forwards"], "forwards")
    return tasks


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--compare", type=Path)
    parser.add_argument("--export", type=Path)
    parser.add_argument("--summary", type=Path, help="Write the checked archive projection to a new file")
    args = parser.parse_args()
    if args.export and not args.compare:
        parser.error("An export needs fresh reports")
    if args.summary and args.compare:
        parser.error("Only checked-in reports can be summarized")
    archive = json.loads(gzip.decompress(older.ARCHIVED.read_bytes()))
    older.verify(archive)
    if args.compare:
        package = collect(args.compare, archive)
    else:
        package = json.loads(gzip.decompress(EXTRA.read_bytes()))
    tasks = verify(package, archive)
    if args.export:
        blob = json.dumps(package, ensure_ascii=False, allow_nan=False).encode("utf8")
        args.export.parent.mkdir(exist_ok=True, parents=True)
        with args.export.open("xb") as f:
            f.write(gzip.compress(blob, mtime=0))
    elif args.compare:
        require(package == json.loads(gzip.decompress(EXTRA.read_bytes())), "Rerun mismatch")
    if not args.export:
        report = dict(prior=sha(older.ARCHIVED), current=sha(EXTRA), tasks=tasks)
        if args.summary:
            with args.summary.open("x", encoding="utf8", newline="\n") as f:
                json.dump(report, f, indent=2, allow_nan=False)
                f.write("\n")
        else:
            require(report == read(SUMMARY), "Dashboard differs from primary evidence")
