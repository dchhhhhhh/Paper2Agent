"""Capture hash receipts from an actual full replay. Later audits need only the repository."""
import argparse
from pathlib import Path

from .generate import HERE, FRESH, DEVELOPMENT, HISTORY, read_json, save, digest
from .results import compare

RECORD=HERE/"repetition.json"


def inventory():
    for root in ("run","confirm"):
        for original in sorted((HERE/root).glob("*/*/*.json")):
            task,s,key=original.parts[-3:]
            if root=="confirm":
                if s!=FRESH:
                    raise ValueError("Unexpected confirmation")
                phase=root
            elif s in HISTORY:
                phase="history"
            elif s==DEVELOPMENT:
                phase="candidates"
            elif s==FRESH:
                phase="fresh"
            else:
                raise ValueError("Unexpected collection")
            yield "/".join((phase,task,s,Path(key).stem)),original


def capture(output):
    report=read_json(output/"comparison.json")
    paths={}
    entries={}
    for key,original in inventory():
        rel=original.relative_to(HERE)
        copy=output/rel
        a,b=read_json(original),read_json(copy)
        if (a["assignment"]!=b["assignment"] or
                a["isolated_cases"]!=b["isolated_cases"]):
            raise ValueError("The replay did not use the same inputs")
        paths[key]=dict(path=rel.as_posix(),original=digest(original),repeat=digest(copy))
        entries[key]=dict(**compare(a["rows"],b["rows"]),same_bytes=digest(copy)==digest(original))
    if entries!=report["records"]:
        raise ValueError("Replay report differs from repeated measurements")
    return dict(replay=digest(HERE/"replay.py"),record=digest(HERE/"records.json"),
                report=report,files=paths)


def verify():
    data=read_json(RECORD)
    report=data["report"]
    if data["replay"]!=digest(HERE/"replay.py") or data["record"]!=digest(HERE/"records.json"):
        raise ValueError("Replay or frozen archive changed")
    totals=dict(observations=0,files=0,identical_files=0,changed_status=0,changed_details=0)
    expected=dict(inventory())
    if set(expected)!=set(data["files"]) or set(expected)!=set(report["records"]):
        raise ValueError("Inconsistent repeated files")
    for key,f in expected.items():
        paths=data["files"][key]
        row=report["records"][key]
        raw=read_json(f)["rows"]
        if (paths["path"]!=f.relative_to(HERE).as_posix() or digest(f)!=paths["original"]
                or row["rows"]!=len(raw) or row["same_bytes"]!=(paths["original"]==paths["repeat"])
                or not set(row["changed_decisions"])<=set(row["changed_details"])<=set(raw)
                or row["same_bytes"] and row["changed_details"]):
            raise ValueError("Inconsistent comparison for "+key)
        totals["files"]+=1
        totals["identical_files"]+=row["same_bytes"]
        totals["observations"]+=len(raw)
        totals["changed_status"]+=len(row["changed_decisions"])
        totals["changed_details"]+=len(row["changed_details"])
    if any(report[k]!=v for k,v in totals.items()):
        raise ValueError("Replay total differs from individual records")
    return dict(**totals,same_summary=report["same_summary"])


if __name__=="__main__":
    cli=argparse.ArgumentParser()
    cli.add_argument("--capture",type=Path)
    cli.add_argument("--compare",type=Path)
    args=cli.parse_args()
    if args.capture:
        save(RECORD,capture(args.capture))
    if args.compare and capture(args.compare)!=read_json(RECORD):
        raise ValueError("Local full replay differs from the recorded repetition")
    print(verify())
