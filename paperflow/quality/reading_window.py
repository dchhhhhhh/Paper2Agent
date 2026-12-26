"""Link a saved requirement to the exact text on the approved local page."""
from __future__ import annotations

from dataclasses import replace
from functools import lru_cache

from paper_analysis import read_paper
from paper_search import Index, allocate, default_questions, normalize, windows
from . import sections
from task_input import load_plan
from ..catalog import ROOT,read,sha
from ..store import signature

STUDY=ROOT/"evidence/accuracy/retrieval"


def excerpt(raw,anchor,margin=275):
    """Map casefolded matches back to original character positions, including length expansions."""
    page=normalize(raw)
    phrase=normalize(anchor).casefold()
    if not phrase or len(phrase)>1200:
        raise ValueError("原文短语为空或过长")
    text=page.casefold()
    start=text.find(phrase)
    if start<0:
        raise ValueError("该页未找到指定原文，请重新核对论文和规格")
    places=[i for i,c in enumerate(page) for _ in c.casefold()]
    lo,hi=places[start],places[start+len(phrase)-1]+1
    return dict(prefix=("…" if lo>margin else "")+page[max(0,lo-margin):lo],match=page[lo:hi],
                suffix=page[hi:hi+margin]+("…" if len(page)>hi+margin else ""),
                occurrences=text.count(phrase))


@lru_cache(maxsize=4)
def extract(card,path,digest):
    pages=tuple(read_paper(replace(load_plan(card),paper_path=path)))
    if sha(path)!=digest:
        raise ValueError("读取过程中论文发生改变")
    return pages


def hit(rows,passages,page,needle):
    if len(rows)!=5:
        raise ValueError("检索记录的问题数量不正确")
    for row in rows:
        if (not isinstance(row,list) or not 1<=len(row)<=3 or len(set(row))!=len(row) or
                not all(type(i)==int and 0<=i<len(passages) for i in row)):
            raise ValueError("段落编号无效")
    return [[j,k] for j,row in enumerate(rows,1) for k,i in enumerate(row,1)
            if passages[i].page==page and needle in passages[i].text.casefold()]


def previews(passages,orders,page,anchor):
    """Only send verified local PDF text for the union of the shown top-three slots."""
    needle = normalize(anchor).casefold()
    if not needle or not set(orders) <= set("ABCDEFGHIJKW") or "A" not in orders:
        raise ValueError("无效的检索方案或原文短语")
    refs = set()
    for rows in orders.values():
        hit(rows, passages, page, needle)
        refs.update(i for row in rows for i in row)
    result = {}
    for i in sorted(refs):
        passage = passages[i]
        if passage.page == page and needle in passage.text.casefold():
            text = excerpt(passage.text,anchor,165)
        else:
            text = dict(prefix=passage.text[:330]+("…" if len(passage.text)>330 else ""),
                        match="",suffix="")
        result[str(i)] = dict(page=passage.page,offset=passage.offset,
                              **{key:text[key] for key in ("prefix","match","suffix")})
    return result


def locate(profile,pages,page,anchor,digest):
    pieces=list(windows(pages))
    questions=default_questions(read(profile.card)["experiment"])
    needle=normalize(anchor).casefold()
    idx=Index(s.text for s in pieces)
    scores=[idx.shortlist(x)[1] for x in questions]
    lexical=[sorted(range(len(row)),key=lambda i:-row[i]) for row in scores]
    bm25=[r[:3] for r in lexical]
    roles=sections.map_windows(pages)
    ranks={"A":hit(bm25,pieces,page,needle)}
    orders={"A":bm25,"W":allocate(lexical)}
    if set(roles).intersection(sections.GUIDE):
        orders.update(I=sections.display(roles,lexical),J=sections.spread(roles))
    ranks.update({k:hit(v,pieces,page,needle) for k,v in orders.items() if k!="A"})
    doc=STUDY/"course.json"
    cache="missing"
    if doc.is_file():
        # Ranking is optional. Never withhold the original text when a cache is stale.
        cache="unavailable"
        try:
            study=read(doc)
            result=study["results"][profile.folder]
            question=read(ROOT/"evidence/paper_search/cases.json")[profile.folder]["question"]
            if (study["program"]==sha(STUDY/"course.py") and study["policy"]==sha(STUDY/"COURSE_PLAN.md") and
                    result["key"]==signature([idx.texts,[question,*questions]]) and
                    result["paper"]==digest and result["card"]==sha(profile.card) and
                    result["general"]["A"]["top"]==bm25 and
                    study["model"]==sha(STUDY/"final.json")):
                raw={name:result["general"][name]["top"] for name in "BCDEFG"}
                archived=result["orders"]
                if [v["A"] for v in archived]!=lexical:
                    raise ValueError("关键词完整顺序已变化")
                learned=[v["D"] for v in archived]
                if allocate(learned)!=raw["G"] or [v[:3] for v in learned]!=raw["D"]:
                    raise ValueError("原始排序与展示位置不一致")
                if "I" in orders:
                    raw.update(H=sections.display(roles,learned),K=sections.display(roles,learned,1))
                extra={name:hit(rows,pieces,page,needle) for name,rows in raw.items()}
                ranks.update(extra)
                orders.update(raw)
                cache="verified_inputs"
        except (ValueError,TypeError,KeyError,IndexError,OSError):
            pass
    snippets=previews(pieces,orders,page,anchor)
    for key,row in snippets.items():
        row["section"]=roles[int(key)]
    return dict(matches=ranks,questions=questions,cache=cache,orders=orders,
                previews=snippets,
                in_any_window=any(p.page==page and needle in p.text.casefold() for p in pieces))


def inspect_page(job,key):
    profile=job.profile
    if key not in {k for k,_,_ in profile.topics} or not job.has("spec.json") or not job.has("inputs.json"):
        raise ValueError("没有可核对的机制")
    spec=job.get("spec.json")
    inputs=job.get("inputs.json")
    release=read(ROOT/"paperflow/releases.json")[profile.key]
    digest=release["paper"]
    if (spec["profile"]!=profile.key or spec["inputs_sha256"]!=job.token("inputs.json") or
            sha(profile.card)!=release["task"] or job.paper.is_symlink() or
            inputs["files"]["paper"]["sha256"]!=digest or sha(job.paper)!=digest):
        raise ValueError("任务、规格与论文版本不匹配")
    rows=[r for r in spec["mechanisms"] if r["id"]==key]
    pages=extract(profile.card,job.paper,digest)
    if len(rows)!=1 or type(rows[0]["page"]) is not int or not 1<=rows[0]["page"]<=len(pages):
        raise ValueError("机制或页码无效")
    anchor,page=rows[0]["anchor"],rows[0]["page"]
    return dict(id=key,page=page,paper=digest,review_required=True,training_authorized=False,remote_calls=0,
                text=excerpt(pages[page-1],anchor),**locate(profile,pages,page,anchor,digest))
