"""Bounded summaries only. Question identifiers and source scores stay in the study."""
from .dashboard import count, interval, number, sha, source

ARMS = "DHGE"


def require(ok):
    if not ok:
        raise ValueError("章节权重的题目计数与原文证据不一致")


def summary(folder, scores):
    rows, examples = [], []
    for part in ("confirm", "dev"):
        result = source(folder, part+"-effect.json")
        if result is None:
            return None
        raw = source(folder, part+"-choices.json")
        require(result["inputs"] == sha(folder/(part+"-choices.json"))
                and raw["fit"] == sha(folder/(part+"-bias.json"))
                and result["answers"] == sha(folder/(part+".jsonl")))
        original, = [r for r in scores if r["split"] == part]
        for metric in ("any_of", "sets"):
            report = result[metric]
            n = count(report["n"], 1100)
            hits = {a: count(report["hits"][a], n) for a in ARMS}
            require(n > 0 and original[metric]["n"] == n and original[metric]["hits"]["D"] == hits["D"])
            diff = report["comparisons"]["E-D"]
            gain, lost = (count(diff[k], n) for k in ("gained","lost"))
            change = number(diff["delta_pp"], -100, 100)
            bounds = interval(diff["cluster95_pp"])
            require(gain-lost == hits["E"]-hits["D"] and lost <= hits["D"] and gain+hits["D"] <= n
                    and change == round(100*(gain-lost)/n, 4) and -100 <= bounds[0] <= bounds[1] <= 100)
            rows.append(dict(split=part, metric=metric, n=n, hits=hits, gain=gain, lost=lost,
                             change=change, bounds=bounds))
        if part == "dev":
            for label, n in (("reference", 20), ("additional", 5)):
                x = result["course"][label]
                hits = {a: count(x["hits"][a], n) for a in ARMS}
                papers = [x["papers"][k] for k in ("forecast","dkd","simvp","tdgnn")]
                require(x["n"] == n == sum(count(p["n"], n) for p in papers))
                require(all(sum(count(p["hits"][a],p["n"]) for p in papers) == hits[a] for a in ARMS))
                examples.append(dict(group=label, n=n, hits=hits))
    return dict(rows=rows, course=examples)
