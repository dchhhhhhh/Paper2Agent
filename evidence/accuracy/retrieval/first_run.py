"""Fit a query-free initial reading list and publish candidate indices before scoring."""
import argparse
import json
from pathlib import Path

import numpy as np

from evidence.paper_search.qasper import labels
from paper_search import normalize, read_paper, windows
from paperflow.catalog import BENCH, read, sha
from paperflow.quality import first_read as fr, sections
from paperflow.store import signature, atomic
from task_input import load_plan
from . import cache, first_score as audit
from .metrics import check, partition


def extract(body):
    seen = {}
    for span in body:
        role = sections.title_role(span["section_name"])
        for s in span["paragraphs"]:
            if s and s.strip():
                seen.setdefault(normalize(s), role if role in sections.GUIDE else "other")
    return list(seen), list(seen.values())


def fit(archive, part):
    x, weights, catalog = [], [], []
    for uid, article in cache.load(archive, "train").items():
        if part == "confirm" and partition(uid) != "fit":
            continue
        passages, roles = extract(article["full_text"])
        check(passages == cache.texts(article), "Wrong paragraph order")
        positions = {text:i for i,text in enumerate(passages)}
        target = np.zeros(len(passages))
        hits = 0
        for q in article["qas"]:
            ids = labels(q["answers"],positions)["any_of"]
            if ids:
                target[ids] += 1./len(ids)
                hits += 1
        catalog.append([uid,hits,signature([passages,roles,target.tolist()])])
        if not hits:
            continue
        x.append(np.array(fr.design(passages, roles),dtype=np.float64))
        weights.append(target)
    lengths = [len(t) for t in weights]
    heads = np.cumsum([0,*lengths[:-1]])
    X, y = np.concatenate(x), np.concatenate(weights)
    mass = np.add.reduceat(y,heads)
    truth = X.T @ y

    def evaluate(beta, hessian=False):
        pred = X @ beta
        offset = np.maximum.reduceat(pred,heads)
        exps = np.exp(pred-np.repeat(offset,lengths))
        den = np.add.reduceat(exps,heads)
        loss = mass @ (offset+np.log(den)) - truth @ beta + 2.*(beta @ beta)
        post = exps*np.repeat(mass/den,lengths)
        estimated = X.T @ post
        g = estimated-truth+4.*beta
        if not hessian:
            return loss, g, estimated
        avg = np.add.reduceat(X*post[:,None],heads,axis=0)/mass[:,None]
        residual = X-np.repeat(avg,lengths,axis=0)
        h = residual.T @ (residual*post[:,None]) + 4.*np.eye(len(beta))
        return loss, g, estimated, h

    beta = np.zeros(X.shape[1])
    initial = float(evaluate(beta)[0])
    for _ in range(40):
        prev, grad, _, h = evaluate(beta,True)
        if np.max(np.abs(grad)) < 1.e-7:
            break
        direction = np.linalg.solve(h,grad)
        for j in range(24):
            candidate = beta-direction/(2.**j)
            if evaluate(candidate)[0] <= prev+1.e-9:
                break
        else:
            raise ValueError("Descent failed")
        beta = candidate
    loss, grad, model = evaluate(beta)
    result = dict(code=audit.code(), part=part, archive=audit.ARCHIVE,
                  features=list(fr.NAMES), weights=beta.tolist(), eligibility=len(x),
                  papers=len(catalog), questions=sum(row[1] for row in catalog), index=signature(catalog),
                  observed=truth.tolist(), estimated=model.tolist(), initial=initial, cost=float(loss),
                  gradient=grad.tolist())
    audit.validate(result,part)
    return result


def plan(passages, roles, weights):
    rows = fr.design(passages,roles)
    lengths = [len(s.split()) for s in passages]
    scores = fr.order(weights,rows)
    cues = [fr.technical(x) for x in rows]
    return dict(body=signature([passages,roles]), groups="".join(s[0] for s in roles),
                lengths=lengths, scores=scores, cues=cues,
                choices=fr.select(roles,lengths,scores,cues))


def score_inputs(archive, path, part):
    check(sha(path) == sha(audit.HERE/path.name), "Publish the fit before making lists")
    config = read(path)
    audit.validate(config,part)
    w = config["weights"]
    corpus = {}
    for uid, article in cache.load(archive, "train" if part=="confirm" else "dev").items():
        if part == "confirm" and partition(uid)!="confirm":
            continue
        texts, groups = extract(article["full_text"])
        check(texts == cache.texts(article) and texts, "Different bodies")
        corpus[uid] = plan(texts, groups, w)
    course = {}
    if part == "dev":
        for name in audit.COURSE:
            card = BENCH/name/"task.json"
            experiment = load_plan(card)
            before = sha(experiment.paper_path)
            pages = read_paper(experiment)
            texts = [s.text for s in windows(pages)]
            course[name] = dict(plan(texts,sections.map_windows(pages),w),
                                paper=before, card=sha(card))
            check(before == sha(experiment.paper_path), "Paper changed")
    return dict(part=part, code=audit.code(), model=sha(path), corpus=corpus, course=course)


def save(path,data):
    payload = (json.dumps(data,separators=(",",":"),allow_nan=False)+"\n").encode()
    if path.exists():
        check(path.read_bytes() == payload, "Existing result differs")
    else:
        atomic(path,payload)
    print(path.name,len(payload),sha(path))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--archive",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--part",choices=("confirm","dev"),required=True)
    p.add_argument("--stage",choices=("fit","lists"),required=True)
    args = p.parse_args()
    model = args.out/("first-"+args.part+"-model.json")
    if args.stage == "fit":
        fit_record = fit(args.archive,args.part)
        save(model,fit_record)
        print(fit_record["eligibility"],fit_record["questions"],max(map(abs,fit_record["gradient"])))
    else:
        data = score_inputs(args.archive,model,args.part)
        audit.validate_lists(data,args.out,args.part)
        save(args.out/("first-"+args.part+"-lists.json"),data)
