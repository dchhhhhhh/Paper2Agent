"""Transfer a frozen paragraph ranker to the four existing course papers. No text exported."""
from __future__ import annotations

import argparse
from pathlib import Path

import paper_search as q
from evidence.paper_search.cases import CASES, ROOT
from paperflow.catalog import read,sha
from paperflow.store import atomic,canonical,signature
from run_experiment import exclusive_run
from .metrics import check

HERE=Path(__file__).resolve().parent
OLD=ROOT/"evidence/paper_search"


def paper(name):
    card=ROOT/"examples/reproducebench"/name/"task.json"
    item=q.load_plan(card)
    sections=list(q.windows(q.read_paper(item)))
    text=[p.text for p in sections]
    queries=[CASES[name][0],*q.default_questions(item.experiment)]
    return sections,q.Index(text),queries,dict(paper=sha(item.paper_path),card=sha(card),
                 key=signature([text,queries]),model=q.REVISION,passages=len(text))


def cache(folder,dest):
    model=q.CrossEncoder(folder,threads=1)
    for name in CASES:
        sections,index,questions,info=paper(name)
        file=dest/(name+".json")
        if not file.exists():
            scores=[q.full_rank(index,x,model)[3] for x in questions]
            atomic(file,canonical(dict(info=info,scores=scores,digest=signature(scores))))
        doc=read(file)
        check(doc["info"]==info and doc["digest"]==signature(doc["scores"]),"Cache changed")
        print(name,len(sections),len(questions),flush=True)


def order(index,question,scores,models):
    from paperflow.quality import reranking as rr
    pool,lexical=index.shortlist(question)
    a=rr.lexical_order(lexical)
    b=rr.ranked(lexical,scores,limit=12)
    c=rr.ranked(lexical,scores)
    d=rr.ranked(lexical,rr.predict(models,rr.features(index,question,lexical,scores)))
    check(pool==a[:12] and set(pool)==set(b),"Changed shortlist")
    return dict(A=a,B=b,C=c,D=d,E=q.combine_orders(a,c))


def label(name,sections,queries,info,ranks):
    # Evaluation inputs are loaded here, after all full rankings are complete.
    case=read(OLD/"cases.json")[name]
    old=read(OLD/"coverage.json")[name]
    _,src,anchor_index=CASES[name]
    file=ROOT/"evidence"/src/"mechanisms.json"
    check(case["paper_sha256"]==info["paper"] and case["question"]==queries[0] and
          case["card_sha256"]==info["card"] and sha(file)==case["label_sha256"]
          and case["passages"]==len(sections),"Paper, question or label changed")
    data=read(file)["mechanisms"]
    check(len(data)==5,"Expected five existing mechanisms")
    def locations(record):
        return [i for i,s in enumerate(sections) if s.page==record["page"]
                  and q.normalize(record["anchor"]).casefold() in s.text.casefold()]
    target=locations(data[anchor_index])
    check(bool(target),"No focus phrase")
    focus={key:next((j for j,i in enumerate(seq,1) if i in target),None)
           for key,seq in ranks[0].items()}
    def displayed(indices):
        return [dict(page=sections[i].page,offset=sections[i].offset) for i in indices]
    check(case["pool"]==[dict(page=sections[i].page,word=sections[i].offset,
          final_rank=ranks[0]["B"].index(i)+1,target=i in target) for i in ranks[0]["A"][:12]],
          "Focused baseline differs")
    groups={k:[r[k][:3] for r in ranks[1:]] for k in ranks[0]}
    groups["F"]=q.allocate([r["E"] for r in ranks[1:]])
    groups["G"]=q.allocate([r["D"] for r in ranks[1:]])
    matched=[locations(m) for m in data]
    summaries={}
    for key,rows in groups.items():
        found={x for row in rows for x in row}
        covered=[i+1 for i,L in enumerate(matched) if found.intersection(L)]
        if key in ("A","B"):
            prior=old["bm25" if key=="A" else "bm25_minilm"]
            check(prior["queries"]==queries[1:] and prior["selected"]==[displayed(row) for row in rows]
                  and prior["counts"].get("in_shortlist",0)==len(covered),
                  "Original slot locations differ")
        summaries[key]=dict(top=rows,covered=covered,distinct=len(found))
    return dict(**info,focus_locations=target,focus_rank=focus,mechanism_locations=matched,
                first=ranks[0],general=summaries,anchors=sha(file),orders=ranks[1:],
                positions=[[s.page,s.offset] for s in sections])


def compare(local,folder,dest):
    import torch
    from paperflow.quality.reranking import restore
    torch.set_num_threads(1)
    check(sha(folder/"final.json")==read(folder/"refit.json")["model"] and
          sha(folder/"refit.json")==read(folder/"dev-freeze.json")["refit"],"Expected the final frozen ranker")
    models=restore(folder/"final.json")
    results={}
    for name in CASES:
        sections,index,queries,info=paper(name)
        data=read(local/(name+".json"))
        check(info==data["info"] and data["digest"]==signature(data["scores"]),"Cache changed")
        ranks=[order(index,x,y,models) for x,y in zip(queries,data["scores"],strict=True)]
        results[name]=label(name,sections,queries,info,ranks)
    coverage={k:sum(len(v["general"][k]["covered"]) for v in results.values()) for k in "ABCDEFG"}
    data=dict(program=sha(__file__),policy=sha(HERE/"COURSE_PLAN.md"),model=sha(folder/"final.json"),
              evaluation=sha(folder/"dev-freeze.json"),coverage=coverage,results=results)
    file=dest/"course.json"
    if file.exists():
        check(read(file)==data,"Changed course results")
    else:
        atomic(file,canonical(data))
    print(coverage,{k:v["focus_rank"] for k,v in results.items()})


if __name__=="__main__":
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--cache",type=Path,required=True)
    ap.add_argument("--model-dir",type=Path)
    ap.add_argument("--frozen",type=Path)
    ap.add_argument("--out",type=Path)
    args=ap.parse_args()
    if args.model_dir and not args.frozen:
        with exclusive_run(args.cache):
            cache(args.model_dir,args.cache)
    elif args.frozen and args.out and not args.model_dir:
        with exclusive_run(args.out):
            compare(args.cache,args.frozen,args.out)
    else:
        ap.error("First --model-dir, then --frozen and --out")
