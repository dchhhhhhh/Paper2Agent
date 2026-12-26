"""Reopen a frozen model, only then evaluate an entire unseen partition."""
from __future__ import annotations

from paperflow.catalog import read, sha
from paperflow.store import canonical
from paperflow.quality import reranking as rr
from . import metrics as m, train


def score(archive,location,out,part):
    chosen=train.frozen(location,out)
    info=dict(selection=sha(out/"selection.json"))
    file=out/"selected.json"
    if part=="dev":
        file=out/"final.json"
        refit=read(out/"refit.json")
        m.check(refit["model"]==sha(file) and refit["digest"]==read(file)["digest"] and
                refit["selection"]==info["selection"] and refit["inputs"]==train.metadata(location)
                and refit["confirmation"]==sha(out/"confirm-freeze.json"),"Refitted model changed")
        info["refit"]=sha(out/"refit.json")
        info["cache"]=sha(location/"dev/ready.json")
    else:
        m.check(part=="confirm","Unknown evaluation stage")
    info["weights"]=sha(file)
    model=read(file)
    m.check((model["data"]["architecture"],model["data"]["epochs"])==(chosen["kind"],chosen["epoch"]),
            "Selected training policy changed")
    nets=rr.decode(model)
    rows=[train.infer(e,nets) for e in train.examples(archive,location,part)]
    if part=="dev":
        m.parity(rows)
        train_ids=train.cache.load(archive,"train")
        m.check(not set(train_ids) & {r["paper"] for r in rows},"Paper collision")
        qids={q["question_id"] for doc in train_ids.values() for q in doc["qas"]}
        m.check(not qids & {r["id"] for r in rows},"Question collision")
    stats=m.report(rows)
    records=out/(part+".jsonl")
    summary=out/(part+"-scores.json")
    train.put(records,b"".join(map(train.compact,rows)))
    train.put(summary,canonical(stats))
    info.update(results=sha(summary),records=sha(records))
    train.put(out/(part+"-freeze.json"),canonical(info))
    print(part,info)
    print({k:{a:h["count"] for a,h in stats[k]["hits"].items()} for k in ("any_of","sets")})


if __name__=="__main__":
    train.cli({part:(lambda a,l,o,p=part:score(a,l,o,p)) for part in ("confirm","dev")})
