"""Score the frozen section study from integer positions. PDF access is optional."""
from __future__ import annotations

import argparse
from collections import Counter
from pathlib import Path

from paper_search import normalize, windows
from paperflow.quality import sections
from paperflow.store import atomic, canonical, signature
from . import metrics as m, course_check as audit

HERE = Path(__file__).resolve().parent
EVIDENCE = HERE.parents[1]
ROOT = EVIDENCE.parent
CONTROLS = "WGHIJK"
BASE = {"forecast":"auto_verification/itransformer/extract/mechanisms.json",
        "dkd":"auto_verification/dkd/extract/mechanisms.json",
        "simvp":"transfer_blind/generated/simvp/r1/extract/mechanisms.json",
        "tdgnn":"transfer_blind/generated/tdgnn/r1/extract/mechanisms.json"}
EXTRA = {"forecast":["p0_live/itransformer/spec.json","accuracy/width/extract/mechanisms.json"],
         "dkd":["p0_live/dkd/spec.json"],
         **{k:[f"transfer_blind/generated/{k}/r{i}/extract/mechanisms.json" for i in (2,3)]
            for k in ("simvp","tdgnn")}}


def save(path, doc, write):
    if not path.is_file() and write:
        atomic(path, canonical(doc))
    m.check(audit.read(path) == doc, "Stored scores disagree: "+path.name)


def validated(out):
    freeze = audit.read(out/"sections-frozen.json")
    for key, path in dict(dev=out/"sections-dev.jsonl", course=out/"sections-course.json",
            model=HERE/"final.json", policy=HERE/"SECTIONS.md", program=HERE/"section_rank.py",
            features=ROOT/"paperflow/quality/reranking.py", navigation=Path(sections.__file__)).items():
        m.check(freeze[key] == m.digest(path), "Frozen input changed: "+key)
    m.check(freeze["source"] == audit.read(HERE/"dev-freeze.json")["cache"], "Different features")
    books = audit.read(out/"sections-course.json")
    old = audit.read(HERE/"course.json")["results"]
    m.check(set(old) == set(books) == set(BASE), "Task count")
    for name, book in books.items():
        previous = old[name]
        m.check(all(book[k] == previous[k] for k in ("paper","card","key","positions")) and
                all(book[k] == [row[k] for row in previous["orders"]] for k in ("A","D")),
                "Different paper or original ranking")
        slots = book["slots"]
        n = len(book["positions"])
        m.check(len(book["roles"]) == n and set(book["roles"]) <= {"method","experiment","other"}
                and slots["G"] == previous["general"]["G"]["top"] and
                slots == sections.variants(book["roles"],book["A"],book["D"]), "Incorrect slot selection")
        m.check(slots["W"] == audit.diverse(book["A"]) and
                [row[0] for row in slots["K"]] == [row[0] for row in slots["G"]],
                "First-round or keyword mismatch")
        for key in CONTROLS:
            positions = [i for row in slots[key] for i in row]
            audit.numbers(positions,n)
            m.check(len(positions)==15 and all(len(row)==3 for row in slots[key]), "Unmatched budget")
    return books, old


def records(books, old, saved, locate):
    """Separate page matching from ranking. Do not publish text, only window indices."""
    groups = {}
    for name, book in books.items():
        pieces = None
        if locate:
            from paper_analysis import read_paper
            from task_input import load_plan
            task = load_plan(ROOT/"examples/reproducebench"/name/"task.json")
            pages = read_paper(task)
            pieces = list(windows(pages))
            m.check(m.digest(task.paper_path)==book["paper"] and
                    sections.map_windows(pages)==book["roles"] and
                    [[p.page,p.offset] for p in pieces]==book["positions"],"PDF mismatch")
        entries = []
        for j, source in enumerate([BASE[name], *EXTRA[name]]):
            data = audit.read(EVIDENCE/source)["mechanisms"]
            m.check(len(data)==5, "Changed extraction length")
            for k, item in enumerate(data):
                phrase = normalize(item["anchor"]).casefold()
                page = item["page"]
                m.check(bool(phrase), "Empty anchor")
                if locate:
                    ids = [i for i, p in enumerate(pieces) if p.page == page and phrase in p.text.casefold()]
                else:
                    ids = saved[name][j*5+k]["ids"]
                audit.numbers(ids,len(book["positions"]))
                m.check(all(book["positions"][i][0] == page for i in ids), "Page mismatch")
                if not j:
                    m.check(ids==old[name]["mechanism_locations"][k],"Initial anchors changed")
                entries.append(dict(group=j,index=k+1,source=source,digest=m.digest(EVIDENCE/source),
                                    key=signature([page,phrase]),ids=ids))
        groups[name] = entries
    return groups


def classify(data):
    """Disjoint additional windows, in the fixed order of the registered extraction files."""
    seen = set()
    covered = set()
    for row in data:
        ids = set(row["ids"])
        if row["group"] == 0:
            kind = "reference"
        elif not ids:
            kind = "absent"
        elif row["key"] in seen:
            kind = "duplicate"
        elif ids & covered:
            kind = "overlap"
        else:
            kind = "additional"
        if kind in ("reference","additional"):
            covered.update(ids)
        seen.add(row["key"])
        yield kind


def course_counts(books, labels):
    results = {}
    for name, book in books.items():
        samples = []
        for item, tag in zip(labels[name],classify(labels[name]),strict=True):
            hit = [a for a in CONTROLS if any(set(row).intersection(item["ids"])
                                             for row in book["slots"][a])]
            samples.append(dict(tag=tag, hit=hit))
        results[name] = dict(samples=samples, distinct={a:len({i for row in book["slots"][a] for i in row})
                                            for a in CONTROLS}, sections=dict(Counter(book["roles"])))
    counts = {}
    for key in ("reference","extra","additional"):
        rows = []
        by_paper = {}
        for name, summary in results.items():
            group = [r["hit"] for r in summary["samples"] if (r["tag"]!="reference" if key=="extra"
                                                             else r["tag"]==key)]
            rows.extend(group)
            by_paper[name] = dict(n=len(group),hits={a:sum(a in row for row in group) for a in CONTROLS})
        contrasts = {}
        for left, right in (("H","G"),("I","W"),("H","J"),("K","G")):
            contrasts[left+"-"+right] = dict(gained=sum(left in r and right not in r for r in rows),
                                             lost=sum(right in r and left not in r for r in rows))
        counts[key] = dict(n=len(rows),hits={a:sum(a in r for r in rows) for a in CONTROLS},
                           comparisons=contrasts, papers=by_paper)
    m.check(counts["reference"]["n"]==20 and counts["extra"]["n"]==35, "Wrong denominators")
    return dict(records=results, counts=counts, tags=dict(Counter(s["tag"] for doc in results.values()
                                                                  for s in doc["samples"])))


def questions(out):
    raw = m.records(out/"sections-dev.jsonl")
    previous = m.records(HERE/"dev.jsonl")
    m.parity(previous)
    rows = []
    for r, old in zip(raw,previous,strict=True):
        n = old["n"]
        audit.numbers(r["order"],n)
        audit.numbers(r["available"],n)
        m.check(len(r["order"])==n and r["order"][:3]==r["D"] and
                all(old[k]==r[k] for k in ("paper","id","D")), "Original dev ranking changed")
        available = set(r["available"])
        m.check(r["role"] in ("method","experiment","other") and
                (r["role"]!="other" or not available),"Unknown target role")
        for arm, keep in (("H",0),("K",1)):
            order = r["order"]
            rerank = order[:keep]+[i for i in order[keep:] if i in available]+[
                                  i for i in order[keep:] if i not in available]
            m.check(rerank[:3]==r[arm], "Incorrect section ordering")
        rows.append((r,old))
    stats = {}
    for key in ("all","active","method","experiment"):
        items = [(r,old) for r,old in rows if key=="all" or
                 r["available"] and (key=="active" or key==r["role"])]
        report = dict(n=len(items),papers=len({r["paper"] for r,_ in items}),
                      changed={a:sum(set(r[a])!=set(r["D"]) for r,_ in items) for a in "HK"})
        for k,field in enumerate(("any_of","sets")):
            hits = [{a:m.top3(r[a],old)[k] for a in "DHK"} for r,old in items if old[field]]
            pairs = {a:dict(gained=sum(h[a] and not h["D"] for h in hits),
                            lost=sum(h["D"] and not h[a] for h in hits)) for a in "HK"}
            report[field] = dict(n=len(hits),hits={a:sum(h[a] for h in hits) for a in "DHK"},
                                 comparisons=pairs)
        stats[key] = report
    return stats


def run(out=HERE, *, locate=False, write=False):
    books, old = validated(out)
    path = out/"sections-locations.json"
    labels = records(books,old,None if locate else audit.read(path),locate)
    save(path,labels,write and locate)
    result = dict(frozen=m.digest(out/"sections-frozen.json"), locations=m.digest(path),
                  original=m.digest(HERE/"course.json"), questions=m.digest(HERE/"dev.jsonl"),
                  scoring=m.digest(Path(__file__)), course=course_counts(books,labels), dev=questions(out))
    save(out/"sections-scores.json", result, write)
    print(result["course"]["tags"])
    for key, item in result["course"]["counts"].items():
        print(key, item["n"], item["hits"], item["comparisons"]["H-G"])
    for key, item in result["dev"].items():
        print(key, item["n"], *(item[k]["hits"] for k in ("any_of","sets")))
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=HERE)
    parser.add_argument("--locate", action="store_true", help="Recompute anchor positions from PDFs")
    parser.add_argument("--write", action="store_true")
    a = parser.parse_args()
    run(a.root, locate=a.locate, write=a.write)
