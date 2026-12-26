"""Paper-only section navigation for locating equations, methods and evaluation details."""
from __future__ import annotations

import re

from paper_search import allocate, normalize, windows

# A numbered section with a single integer, not a subsection, citation or decimal.
NUMBER = re.compile(r"^(\d{1,2})[.)]?\s+([A-Za-z].{0,94})$")
GUIDE = ("method", "method", "method", "experiment", "experiment")
OTHER = "other"


def title_role(title):
    compact = re.sub("[^a-z]", "", (title or "").lower())
    if compact.startswith(("references", "bibliography", "appendix", "conclusion",
                           "acknowledg", "ethics", "supplementary", "discussionandconclusion")):
        return "stop"
    if compact.startswith(("related", "introduction", "motivation", "background",
                           "previous", "preliminar", "overview", "abstract", "priorwork")):
        return OTHER
    if compact.startswith(("experiment", "evaluation", "implementationdetail", "empirical",
                           "trial", "result", "ablation", "benchmark", "data", "training",
                           "analysis", "setup", "hyperparameter", "metric", "corpus", "baseline")):
        return "experiment"
    if compact.startswith(("approach", "method", "system", "model", "algorithm", "architecture",
                           "objective", "framework", "proposed", "our", "loss", "theproposed")):
        return "method"
    return "unknown"


def topic(question):
    """Identify a narrow set of English questions using only their own wording."""
    words = set(re.findall("[a-z]+", question.lower()))
    methods = bool(words.intersection(("architecture architectures mechanism mechanisms method methods "
                 "function functions loss objective objectives encoder decoder layers attention "
                 "approach approaches algorithm algorithms model models features embedding embeddings").split()))
    metrics = bool(words.intersection(("data dataset datasets corpora corpus benchmark benchmarks evaluation "
                 "evaluate evaluated metric metrics test testing performance outperform accuracy score scores "
                 "baseline baselines results parameters hyperparameters experiments samples split training").split()))
    if metrics == methods:  # ambiguous or unrecognized
        return OTHER
    return "method" if methods else "experiment"


def boundaries(pages):
    """Infer an ordered outline. Positions count normalized words across pages."""
    total = 0
    marks = []
    lengths = []
    for page in pages:
        start = total
        for raw in page.splitlines():
            line = normalize(raw)
            match = NUMBER.fullmatch(line)
            if match and len(match[2].split()) <= 12 and not match[2].endswith((",", ".", ";")):
                n = int(match[1])
                if (not marks and n == 1 and title_role(match[2]) != "stop" and
                        re.sub("[^a-z]", "", match[2].lower()).startswith(("intro", "overview", "background"))):
                    marks.append((total, 1, OTHER))
                elif marks and n == marks[-1][1]+1:
                    marks.append((total, n, title_role(match[2])))
            elif re.sub("[^a-z]", "", line.lower()) in ("references", "bibliography") and marks:
                marks.append((total, 100, "stop"))
            total += len(line.split())
        if total-start != len(normalize(page).split()):
            raise ValueError("Cannot align normalized lines and words")
        lengths.append(total-start)
    out = []
    evaluated = False
    for i, (lo, _, role) in enumerate(marks):
        if role == "stop":
            break
        if role == "experiment":
            evaluated = True
        if role == "unknown":
            # A short model name often denotes the technical body. Avoid
            # inferring it when no later experiment section was identified.
            role = ("method" if not evaluated and
                    any(s == "experiment" for _, _, s in marks[i+1:]) else OTHER)
        hi = marks[i+1][0] if i+1 < len(marks) else total
        if lo < hi and role in ("method", "experiment"):
            out.append((lo, hi, role))
    return lengths, out


def map_windows(pages):
    lengths, spans = boundaries(pages)
    offsets = [0]
    for size in lengths:
        offsets.append(offsets[-1]+size)
    roles = []
    for window in windows(pages):
        start = offsets[window.page-1] + window.offset
        width = len(window.text.split())
        end = start+width
        overlaps = [(min(end, hi)-max(start, lo), role) for lo, hi, role in spans]
        count, role = max(overlaps, default=(0, OTHER))
        roles.append(role if count * 2 > width else OTHER)
    return roles


def promote(order, roles, key, keep=0):
    """Stable partition. Never drop candidates, even on an unrecognized PDF."""
    if keep not in (0, 1) or sorted(order) != list(range(len(roles))):
        raise ValueError("Need a full, unique document order")
    if key not in ("method", "experiment"):
        return list(order)
    return list(order[:keep]) + sorted(order[keep:], key=lambda i: roles[i] != key)


def spread(roles):
    """No learned scores. Assign uniformly spaced passages of each section."""
    all_ids = list(range(len(roles)))
    if not all(k in roles for k in GUIDE):
        n = min(15, len(roles))
        ids = [all_ids[(2*j+1)*len(roles)//(2*n)] for j in range(n)]
        return allocate([ids for _ in GUIDE])
    targets = {}
    for key in dict.fromkeys(GUIDE):
        pool = [i for i in all_ids if roles[i] == key]
        n = min(len(pool), GUIDE.count(key)*3)
        targets[key] = [pool[(2*j+1)*len(pool)//(2*n)] for j in range(n)]
    # Allocate section centers before backfilling short sections.
    seen = {i for ids in targets.values() for i in ids}
    rows = [[] for _ in GUIDE]
    for key in targets:
        qs = [j for j, k in enumerate(GUIDE) if k == key]
        for j, i in enumerate(targets[key]):
            rows[qs[j % len(qs)]].append(i)
    for round_no in range(3):
        for row in rows:
            if len(row) <= round_no:
                i = next((x for x in all_ids if x not in seen), None)
                if i is None:
                    i = next((x for x in all_ids if x not in row), None)
                if i is not None:
                    row.append(i)
                    seen.add(i)
    return rows


def display(roles, orders, keep=0):
    """These five roles are for the existing five fixed prompts in default_questions."""
    if len(orders) != len(GUIDE) or not roles:
        raise ValueError("Use all five default questions on a nonempty article")
    ranked = [promote(row, roles, key, keep) for row, key in zip(orders, GUIDE, strict=True)]
    if keep:
        # Allocate the first slot based on whole-document scores. The best
        # remaining item may differ from order[0] when earlier questions overlap.
        first = allocate(orders, k=1)
        ranked = [head+[j for j in row if j != head[0]]
                  for head,row in zip(first, ranked, strict=True)]
    return allocate(ranked)


def variants(roles, lexical, learned):
    return dict(W=allocate(lexical), G=allocate(learned), H=display(roles, learned),
                I=display(roles, lexical), J=spread(roles), K=display(roles, learned, 1))
