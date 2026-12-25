"""Summarize retrospective diagnostics and compare two earlier references after replay."""
import argparse
import json
import math
from pathlib import Path
from .run import HERE, BLOCKS, recorded, inputs, read_json, save, digest, report
from verification_observer import compare_sites

ARCHIVE = HERE/"run"


def reconcile(trace, previous):
    """Compare with manually located positions, only once the traces are sealed."""
    reference, = previous["comparison"]
    name, field, parents, heads = previous["fields"]
    candidate, = [p for p in trace["pairs"] if (p["function"], p["collection"], p["field"])
                  == (previous["operation"], name, field)]
    if candidate["shape"] != reference["shape"]:
        raise ValueError("Shape difference")
    old = {x["index"]: x for x in reference["records"]}
    rows = {x["index"]: x for x in candidate["records"]}
    if set(old) != set(rows):
        raise ValueError("Incomplete measurement")
    errors = [abs(reference["difference"] - candidate["difference"])]
    for i, r in rows.items():
        if old[i]["parents"] != r["fields"].get(parents, []) or old[i]["origins"] != sorted(r["fields"].get(heads, [])):
            raise ValueError("Mismatch in upstream records")
        for a, b in (("left", "to_first"), ("right", "to_second")):
            if not math.isclose(r[a], old[i][b], rel_tol=1e-6, abs_tol=1e-7):
                raise ValueError("Incompatible measured values")
            errors.append(abs(r[a] - old[i][b]))
    expected = [[k for k, r in old.items() if r[key] == 0] for key in ("to_first", "to_second")]
    if expected != candidate["matches"]:
        raise ValueError("Different node matches")
    return dict(matches=expected, rows=len(rows), difference=candidate["difference"],
                difference_reference=reference["difference"], max_measurement_error=max(errors))


def summarize(root):
    saved = read_json(report.discovery.HERE/"observer.json")
    targets = {r["case"]: r for r in saved}
    observed = {}
    results = {}
    differences = {}
    for block in BLOCKS:
        name = "-".join(block)
        p = root/(name+".json")
        obs = read_json(p)
        path, samples, _ = inputs(*block)
        if digest(path) != obs["program"] or obs["observer"] != digest(HERE.parents[1]/"verification_observer.py"):
            raise ValueError("Code differs")
        original = recorded(*block)
        if list(obs["rows"]) != samples or list(original) != samples:
            raise ValueError("Wrong models")
        def counter(condition):
            return sum(bool(condition(row["trace"])) for row in obs["rows"].values())
        control = obs["rows"][samples[0]]["trace"]
        differences[name] = {k: compare_sites(control, r["trace"]) for k, r in obs["rows"].items()}
        changed = [k for k, r in obs["rows"].items() if not r["same_result"]]
        for k in samples:
            r = obs["rows"][k]
            if r["same_result"] != (r.get("observed", original[k]) == original[k]):
                raise ValueError("Inconsistent observation")
            if obs["program"] == saved[0]["program"] and k in targets:
                observed[k] = reconcile(r["trace"], targets[k])
        results[name] = dict(rows=len(samples), changed=changed, record_sha256=digest(p),
                             matched=counter(lambda t: t["pairs"]),
                             ambiguous=counter(lambda t: any(not x["unique"] for x in t["pairs"])),
                             divergent=counter(lambda t: any(x["difference"] > 0 for x in t["pairs"])),
                             limited=counter(lambda t: t["statistics"].get("limit")),
                             name_errors=counter(lambda t: any(e["kind"]=="NameError" for e in t["exceptions"])),
                             instrumentation_errors=counter(lambda t: t["instrumentation_errors"]))
    if set(observed) != set(targets):
        raise ValueError("Missing references")
    return dict(references=observed, blocks=results, differences=differences,
                total={k:sum(row[k] for row in results.values()) for k,v in results[name].items() if type(v) is int},
                changed=sum(len(row["changed"]) for row in results.values()))


def pack(source):
    """Preserve every measurement, one JSON line per trial, without repeated indentation."""
    ARCHIVE.mkdir(exist_ok=False)
    for block in BLOCKS:
        name = "-".join(block)+".json"
        d = read_json(source/name)
        rows = d.pop("rows")
        with (ARCHIVE/name).open("x", encoding="utf8", newline="\n") as f:
            f.write(json.dumps(d, ensure_ascii=False)[:-1]+', "rows": {\n')
            f.write(",\n".join(json.dumps(k)+":"+json.dumps(v, ensure_ascii=False, allow_nan=False,
                                                separators=(",",":")) for k,v in rows.items()))
            f.write("\n}}\n")
        if read_json(ARCHIVE/name) != read_json(source/name):
            raise ValueError("Changed records")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--store", type=Path)
    parser.add_argument("--compare", type=Path)
    options = parser.parse_args()
    if options.store:
        summarize(options.store)
        pack(options.store)
        save(HERE/"summary.json", summarize(ARCHIVE))
    data = summarize(ARCHIVE)
    if data != read_json(HERE/"summary.json"):
        raise ValueError("Summary differs")
    print(data["total"], "changed", data["changed"], data["references"])
    if options.compare:
        other = summarize(options.compare)
        changed = [k for k in data["blocks"] if read_json(ARCHIVE/(k+".json")) != read_json(options.compare/(k+".json"))]
        print("Changed groups", changed)
        if changed:
            raise SystemExit(1)
