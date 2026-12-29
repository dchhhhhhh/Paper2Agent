"""Build a local reading list before requesting a mechanism, without calling a model service."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from paper_search import windows
from ..catalog import ROOT, read, sha
from . import first_read as fr, focus, sections
from .reading_window import extract

STUDY = ROOT/"evidence/accuracy/retrieval"
VIEWS = {"spread":"J","detail":"T","uniform":"U","learned":"R","limited":"C","within":"B","mechanism":"M"}


def coefficients():
    path = STUDY/"first-dev-model.json"
    lock = STUDY/"first-dev-lists.json"
    if not path.is_file() or not lock.is_file():
        raise ValueError("缺少冻结的阅读参数，请先用分章等距浏览")
    try:
        model = read(path)
        record = read(lock)
        if (record["model"] != sha(path) or record["code"]!=model["code"]
                or model["part"]!="dev" or model["features"]!=list(fr.NAMES)
                or model["code"]["first_read.py"] != sha(fr.__file__)
                or model["code"]["sections.py"] != sha(sections.__file__)
                or model["code"]["paper_search.py"] != sha(ROOT/"paper_search.py")):
            raise ValueError("阅读参数版本不一致，请用分章等距浏览")
        fr.order(model["weights"], [[1.]*len(fr.NAMES)])
        return model["weights"],record["model"]
    except (IndexError,KeyError,TypeError,OSError) as exc:
        raise ValueError("无法核对冻结参数") from exc


def build(pages,mode):
    if mode not in VIEWS:
        raise ValueError("无法识别的阅读方式")
    spans = list(windows(pages))
    if not spans:
        raise ValueError("请使用带文字层的英文 PDF")
    roles = sections.map_windows(pages)
    trained = VIEWS[mode] in ("R","C","B")
    weights, stamp = coefficients() if trained else ([0.]*len(fr.NAMES),None)
    docs = [s.text for s in spans]
    orders = fr.shortlist(docs,roles,weights)
    if mode == "mechanism":
        solution = focus.refine([(p.page, p.offset) for p in spans],
                                [len(s.split()) for s in docs], "".join(r[0] for r in roles),
                                [fr.technical(x) for x in fr.design(docs, roles)], orders["J"], "M")
        orders["M"] = solution["selected"]
    ranked = orders[VIEWS[mode]]
    snippets = []
    for i in sorted(ranked):
        passage = spans[i]
        snippets.append(dict(index=i, page=passage.page, offset=passage.offset, section=roles[i],
                             text=passage.text, words=len(passage.text.split())))
        if mode == "mechanism":
            snippets[-1]["added"] = i not in orders["J"]
    reference = orders["J"] if mode == "mechanism" else orders["U"]
    return dict(version=1, method=mode, pages=len(pages), windows=len(spans), passages=snippets,
                words=sum(s["words"] for s in snippets),
                reference_words=sum(len(docs[i].split()) for i in reference),
                model=stamp, annotated_sections=all(r in roles for r in ("experiment","method")), remote_calls=0,
                review_required=True, training_authorized=False)


def for_task(job, mode):
    """Only open the confirmed task paper. No draft, code or answer is an input."""
    if mode not in VIEWS or not job.has("inputs.json"):
        raise ValueError("请先核对阅读方式与论文材料")
    locked = job.token("inputs.json")
    digest = job.get("inputs.json")["files"]["paper"]["sha256"]
    path = job.paper
    profile = job.profile
    release = read(ROOT/"paperflow/releases.json")[profile.key]
    if (not path.is_file() or path.is_symlink() or sha(path)!=digest or digest!=release["paper"]
            or sha(profile.card)!=release["task"]):
        raise ValueError("任务或论文的版本已变化")
    result = build(extract(profile.card,path,digest),mode)
    if job.token("inputs.json")!=locked or sha(path)!=digest:
        raise ValueError("阅读过程中材料发生了改变")
    return dict(result,paper=digest)


def from_pdf(path,mode):
    from pypdf import PdfReader
    if not path.is_file():
        raise ValueError("找不到指定 PDF")
    before = sha(path)
    with path.open("rb") as stream:
        reader = PdfReader(stream)
        if reader.is_encrypted:
            raise ValueError("请先提供可正常打开的 PDF")
        pages = [(p.extract_text() or "").strip() for p in reader.pages]
    result = build(pages,mode)
    if sha(path)!=before:
        raise ValueError("PDF 已变化，请重新读取")
    return dict(result,paper=before)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--pdf", type=Path, required=True)
    p.add_argument("--view", default="spread", choices=tuple(VIEWS))
    p.add_argument("--out", type=Path, help="Local new JSON file. Contains passages from your PDF.")
    args = p.parse_args()
    data = from_pdf(args.pdf,args.view)
    if args.out:
        with args.out.open("x",encoding="utf-8",newline="\n") as f:
            json.dump(data,f,ensure_ascii=False,allow_nan=False,indent=2)
            f.write("\n")
        print(len(data["passages"]), "段，保存在", args.out)
    else:
        print(json.dumps(data,ensure_ascii=False,allow_nan=False,indent=2))


if __name__=="__main__":
    main()
