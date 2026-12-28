"""Fit a fixed three-way soft prior on top of each frozen QASPER ranker."""
import argparse
from pathlib import Path

import numpy as np
import torch

import paper_search as search
from paperflow.catalog import ROOT, read, sha
from paperflow.store import signature
from paperflow.quality import reranking as rr, sections, section_bias as role
from evidence.paper_search.qasper import labels
from run_experiment import exclusive_run
from . import cache, train, bias_check as verify
from .metrics import check, partition

HERE = Path(__file__).resolve().parent


def solve(rows):
    """One regularized multinomial tilt, with a positive definite 3x3 Hessian."""
    p = np.asarray([r[1] for r in rows], dtype=np.float64)
    q = np.asarray([r[2] for r in rows], dtype=np.float64)
    check(len(rows) > 0 and p.shape == q.shape == (len(rows), 3), "Expected section masses")

    def evaluate(b):
        weights = p*np.exp(b)
        total = weights.sum(1, keepdims=True)
        prob = weights/total
        diff = (prob-q).sum(0)+role.CONSTANT*b
        hessian = np.diag(prob.sum(0)+role.CONSTANT)-prob.T@prob
        loss = np.log(total).sum() - np.sum(q*b) + role.CONSTANT*np.dot(b,b)*.5
        return float(loss), diff, hessian

    b = np.zeros(3)
    for _ in range(25):
        cost, g, h = evaluate(b)
        if abs(g).max() < 1.e-9:
            break
        delta = np.linalg.solve(h, g)
        for power in range(20):
            nxt = b-delta/(2**power)
            if evaluate(nxt)[0] <= cost+1.e-12:
                break
        else:
            raise ValueError("Newton step was not a descent")
        b = nxt
    cost, g, _ = evaluate(b)
    check(float(abs(g).max()) < 1.e-8, "Insufficient convergence")
    return dict(n=len(rows), bias=b.tolist(), change=cost, gradient=g.tolist())


def corpus(args, part, training):
    key = "dev" if not training and part == "dev" else "train"
    papers, manifest = train.inputs(args.archive, args.cache, key)
    ranker = rr.restore(verify.model(part))
    events, ids = [], []
    for i, (uid, doc) in enumerate(papers.items(), 1):
        if part == "confirm" and partition(uid) != ("fit" if training else "confirm"):
            continue
        path = args.cache/key/f"{i:04d}.json"
        check(sha(path) == manifest["hashes"][i-1], "Changed cached file")
        table = {}
        for section in doc["full_text"]:
            tag = sections.title_role(section["section_name"])
            for raw in section["paragraphs"]:
                if raw and raw.strip():
                    table.setdefault(search.normalize(raw), tag if tag in sections.GUIDE else sections.OTHER)
        passages = list(table)
        check(passages == cache.texts(doc), "Changed passage order")
        queries = [(q["question_id"], q["question"]) for q in doc["qas"]]
        dense = cache.read_rows(path, key, uid, passages, queries)
        if not passages:
            check(training, "Unexpected empty evaluation paper")
            continue
        idx, tags = search.Index(passages), list(table.values())
        positions = {s:k for k,s in enumerate(passages)}
        for q, scores in zip(doc["qas"], dense, strict=True):
            topic = sections.topic(q["question"])
            _, lex = idx.shortlist(q["question"])
            z = rr.predict(ranker, rr.features(idx, q["question"], lex, scores))
            if training:
                pos = labels(q["answers"], positions)["any_of"]
                if pos:
                    events.append(role.mass(topic, tags, z, pos))
                    ids.append([uid, q["question_id"]])
            else:
                items = role.candidates(tags, z, rr.ranked(lex, z))
                events.append(dict(id=q["question_id"], paper=uid, topic=topic, items=items))
    return events, signature(ids), sha(args.cache/key/"ready.json")


def course(args):
    books = read(HERE/"sections-course.json")
    ranker = rr.restore(verify.model("dev"))
    samples = {}
    for name, book in books.items():
        cached = read(args.course/(name+".json"))
        info = cached["info"]
        plan = search.load_plan(ROOT/"examples/reproducebench"/name/"task.json")
        pages = search.read_paper(plan)
        index = search.Index(win.text for win in search.windows(pages))
        tags = sections.map_windows(pages)
        questions = search.default_questions(plan.experiment)
        check(info["key"] == book["key"] and sha(plan.paper_path) == info["paper"] == book["paper"]
              and tags == book["roles"] and info["digest"] == signature(cached["scores"]), "Course cache changed")
        rows = []
        for q, scores, order in zip(questions, cached["scores"][1:], book["D"], strict=True):
            _, lex = index.shortlist(q)
            z = rr.predict(ranker, rr.features(index, q, lex, scores))
            check(rr.ranked(lex, z) == order, "Whole document ordering changed")
            rows.append(role.candidates(tags, z, order, 15))
        samples[name] = rows
    return samples


def run(args):
    part = args.stage.split("-")[-1]
    start = args.stage.startswith("fit")
    work = args.out
    if part == "dev":
        verify.review(work, "confirm")
    masses = work/(part+"-bias.json")
    if start:
        rows, order, data = corpus(args, part, True)
        record = dict(part=part, code=verify.programs(), data=data, order=order,
                      model=sha(verify.model(part)), rows=rows,
                      fit={"global": solve(rows), "groups": [solve([r for r in rows if r[0] == k]) for k in range(3)]})
        verify.validate(record, part)
        train.put(masses, train.compact(record))
        print(part, len(rows), record["fit"])
        return
    check(sha(masses) == sha(HERE/masses.name), "Publish the train-only fit before evaluation")
    verify.validate(read(masses), part)
    rows, _, data = corpus(args, part, False)
    candidate = dict(fit=sha(masses), data=data, queries=rows)
    if part == "dev":
        candidate["course"] = course(args)
    train.put(work/(part+"-choices.json"), train.compact(candidate))
    report = verify.review(work, part, writing=True)
    print(part, report["any_of"]["hits"], report["sets"]["hits"])
    if part == "dev":
        print(report["course"]["reference"])


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("archive", "out", "cache", "course"):
        p.add_argument("--"+key, type=Path, required=True)
    p.add_argument("--stage", choices=("fit-confirm", "test-confirm", "fit-dev", "test-dev"), required=True)
    a = p.parse_args()
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    with exclusive_run(a.out):
        run(a)
