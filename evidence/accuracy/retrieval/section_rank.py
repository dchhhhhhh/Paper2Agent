"""Freeze alternative displays before scoring. No draft, source anchor, or answer is used."""
from __future__ import annotations

import argparse
from collections import Counter
from pathlib import Path

import torch

import paper_search as q
from paperflow.catalog import ROOT, read, sha
from paperflow.quality import reranking as rr, sections
from paperflow.store import canonical, signature
from run_experiment import exclusive_run
from . import cache, metrics as m, train as t

HERE = Path(__file__).resolve().parent


def orders(idx, question, dense, nets):
    _, lexical = idx.shortlist(question)
    x = rr.features(idx, question, lexical, dense)
    return rr.lexical_order(lexical), rr.ranked(lexical, rr.predict(nets, x))


def course(folder, nets):
    # Only use the general five queries. The cache digest also includes the
    # earlier focused question string, which is never supplied to the ranker.
    from evidence.paper_search.cases import CASES
    result = {}
    for key, (old_query, _, _) in CASES.items():
        card = ROOT/"examples/reproducebench"/key/"task.json"
        task = q.load_plan(card)
        pages = q.read_paper(task)
        passages = list(q.windows(pages))
        idx = q.Index(win.text for win in passages)
        queries = q.default_questions(task.experiment)
        raw = read(folder/f"{key}.json")
        info = raw["info"]
        m.check(info["key"] == signature([idx.texts, [old_query, *queries]]) and
                raw["digest"] == signature(raw["scores"]) and info["card"] == sha(card) and
                info["paper"] == sha(task.paper_path) and info["model"] == q.REVISION,
                "Text or original features changed")
        lexical, learned = map(list, zip(*(orders(idx, query, scores, nets)
                            for query, scores in zip(queries, raw["scores"][1:], strict=True))))
        roles = sections.map_windows(pages)
        result[key] = dict(card=info["card"], paper=info["paper"], key=info["key"],
                           roles=roles, A=lexical, D=learned,
                           positions=[[win.page, win.offset] for win in passages],
                           slots=sections.variants(roles, lexical, learned))
        print(key, dict(Counter(roles)), flush=True)
    return result


def dev(archive, local, nets):
    papers, ready = t.inputs(archive, local, "dev")
    items = []
    for i, (uid, doc) in enumerate(papers.items(), 1):
        source = local/"dev"/f"{i:04d}.json"
        m.check(sha(source) == ready["hashes"][i-1], "Score cache changed")
        zones = {}
        for section in doc["full_text"]:
            role = sections.title_role(section["section_name"])
            for para in section["paragraphs"]:
                if para and para.strip():
                    zones.setdefault(q.normalize(para), role if role in sections.GUIDE else sections.OTHER)
        m.check(list(zones) == cache.texts(doc), "Paragraph order changed")
        idx = q.Index(zones)
        roles = list(zones.values())
        queries = [(x["question_id"], x["question"]) for x in doc["qas"]]
        scores = cache.read_rows(source, "dev", uid, idx.texts, queries)
        for (qid, query), dense in zip(queries, scores, strict=True):
            _, original = orders(idx, query, dense, nets)
            target = sections.topic(query)
            matches = [i for i, role in enumerate(roles) if role == target and target != sections.OTHER]
            items.append(dict(paper=uid, id=qid, role=target, available=matches, order=original,
                              D=original[:3], H=sections.promote(original, roles, target)[:3],
                              K=sections.promote(original, roles, target, keep=1)[:3]))
    m.check(len(items) == 1005, "Incomplete query list")
    return b"".join(t.compact(row) for row in items)


def run(a):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    model = HERE/"final.json"
    m.check(sha(model) == read(HERE/"refit.json")["model"], "Ranker has changed")
    nets = rr.restore(model)
    first = a.out/"sections-course.json"
    second = a.out/"sections-dev.jsonl"
    t.put(first, canonical(course(a.course, nets)))
    t.put(second, dev(a.archive, a.cache, nets))
    record = dict(questions=1005, model=sha(model), dev=sha(second), course=sha(first),
                  policy=sha(HERE/"SECTIONS.md"), program=sha(__file__), navigation=sha(sections.__file__),
                  features=sha(rr.__file__), source=sha(a.cache/"dev/ready.json"))
    t.put(a.out/"sections-frozen.json", canonical(record))
    print(record)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for path in ("archive", "cache", "course", "out"):
        parser.add_argument("--"+path, type=Path, required=True)
    args = parser.parse_args()
    with exclusive_run(args.out):
        run(args)
