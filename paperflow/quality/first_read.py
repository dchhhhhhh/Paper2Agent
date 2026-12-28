"""A question-free reading list. No model identifiers, answer spans or reference implementations."""
from __future__ import annotations

import math
import re

from . import sections

LIMIT = 15
ARMS = ("U", "R", "C", "J", "B", "T")
NAMES = ("short", "log_words", "words", "position", "position2", "first", "last",
         "method", "experiment", "number", "percent", "equation", "formula_number",
         "citation", "figure", "table", "capital", "author", "define", "mechanism",
         "implementation", "data", "test", "contrast", "result", "example")
CUES = tuple(frozenset(s.split()) for s in (
    "we our ours",
    "denote denotes defined define definition let given where represents corresponds consists",
    "algorithm method model architecture network module layer layers input output encoder decoder "
    "objective function loss attention embedding embeddings proposed approach",
    "optimizer parameters parameter hyperparameter hyperparameters batch epochs epoch learning "
    "schedule implementation implement implemented training train trained dropout iteration",
    "datasets dataset corpus corpora split splits testing validation examples samples labels annotated",
    "measure evaluation evaluated evaluate performance results metrics metric score scores accuracy "
    "precision recall f1 benchmarks benchmark baselines baseline",
    "higher lower compared comparing comparison compare versus better than improve outperforms",
    "report reported shown shows obtain observe observed achieves achieve significant find",
    "example examples instance instances illustration"))


def features(text, role, i, size):
    """Same observable features for prose paragraphs and normalized PDF windows."""
    words = text.split()
    n = len(words)
    if not n or role not in ("method", "experiment", "other") or not 0 <= i < size:
        raise ValueError("Invalid passage")
    p = i/max(size-1, 1)
    tokens = re.findall(r"[a-z]+[0-9]*", text.lower())
    unique = set(tokens)
    numbers = sum(any(c.isdecimal() for c in w) for w in words)
    equation = len(re.findall(r"[=≠≤≥∈∑∏∥∇∂∫→×⊕]|[α-ω]|FORMULA", text))
    capital = len(re.findall(r"\b[A-Z][A-Z0-9]{1,8}\b", text))
    citation = len(re.findall(r"\bet al\b|\b(?:19|20)\d\d\b|CITE|BIBREF|\[\d+", text))
    formula = bool(re.search(r"(?:\(\s*\d{1,2}[a-z]?\s*\)|\beq(?:uation)?s?[. ]|\balgorithm\s+\d)", text, re.I))
    values = [n < 18, math.log1p(n)/5, min(1.,n/200), p, p*p, i==0, i==size-1,
              role=="method", role=="experiment", min(1.,numbers*8/n), "%" in text,
              min(equation,5)/5, formula, min(citation,4)/4, bool(unique & {"fig","figure","figures"}),
              bool(unique & {"table","tables"}), min(capital,6)/6]
    values.extend(min(3,len(unique & terms))/3 for terms in CUES)
    if len(values) != len(NAMES):
        raise ValueError("Unexpected passage features")
    return list(map(float, values))


def design(passages, roles):
    n = len(passages)
    if len(roles) != n or not n:
        raise ValueError("Expected one section per passage")
    return [features(s, role, i, n) for i,(s,role) in enumerate(zip(passages, roles, strict=True))]


def technical(x):
    t = dict(zip(NAMES, x, strict=True))
    return (2*t["equation"]+t["formula_number"]+2*t["define"]+t["mechanism"]
            +2*t["implementation"]+t["data"]+t["test"]-t["citation"]-t["short"])


def even(n, k):
    if not 0 < k <= n:
        raise ValueError("Impossible partition")
    return [(2*j+1)*n//(2*k) for j in range(k)]


def groups(roles):
    """Intervals and the original center. Short sections keep their original backfills."""
    def slices(pool, k):
        n = len(pool)
        centers = even(n,k)
        edges = [0]+[(a+b+1)//2 for a,b in zip(centers, centers[1:])]+[n]
        for j, center in enumerate(centers):
            yield pool[edges[j]:edges[j+1]], pool[center]
    n = len(roles)
    if not all(k in roles for k in sections.GUIDE):
        return list(slices(list(range(n)), min(n, LIMIT)))
    out = []
    for key in dict.fromkeys(sections.GUIDE):
        pool = [i for i,role in enumerate(roles) if role == key]
        out.extend(slices(pool, min(len(pool), sections.GUIDE.count(key)*3)))
    covered = {center for _,center in out}
    # A short section may leave free slots that the older browser filled in order.
    for row in sections.spread(roles):
        for i in row:
            if i not in covered:
                out.append(([i],i))
                covered.add(i)
    return out


def stratify(roles, values):
    # First reserve the old singleton backfills. They can overlap longer intervals.
    bands = groups(roles)
    fixed = {center for pool,center in bands if len(pool)==1}
    chosen = []
    for pool,center in bands:
        available = [i for i in pool if i not in fixed] if len(pool)>1 else pool
        chosen.append(max(available, key=lambda i:(values[i], -abs(i-center), -i)))
    return chosen


def order(coefficients, vectors):
    if len(coefficients)!=len(NAMES) or not all(math.isfinite(t) and abs(t)<100 for t in coefficients):
        raise ValueError("Invalid overview parameters")
    return [math.fsum(a*b for a,b in zip(row,coefficients,strict=True)) for row in vectors]


def select(roles, lengths, scores, rules):
    n = len(roles)
    if not n or not (len(lengths)==len(scores)==len(rules)==n) or not all(
            type(q) is int and q>0 for q in lengths) or not all(map(math.isfinite, [*scores,*rules])):
        raise ValueError("Bad reading list inputs")
    k = min(n,LIMIT)
    full = sorted(range(n), key=lambda i:(-scores[i],i))
    uniform = even(n,k)
    left = sum(lengths[i] for i in uniform)
    capped = []
    for i in full:
        if lengths[i] <= left:
            capped.append(i)
            left -= lengths[i]
            if len(capped)==k:
                break
    centers = list(dict.fromkeys(i for row in sections.spread(roles) for i in row))
    result = dict(U=uniform,R=full[:k],C=capped,J=centers,
                  B=stratify(roles,scores),T=stratify(roles,rules))
    for arm,ids in result.items():
        if len(set(ids))!=len(ids) or len(ids)>k or not ids or (arm!="C" and len(ids)!=k):
            raise ValueError("Overlapping or incomplete reading list")
    return result


def shortlist(passages, roles, coefficients):
    rows = design(passages,roles)
    lengths = [len(s.split()) for s in passages]
    return select(roles,lengths,order(coefficients,rows),[technical(x) for x in rows])
