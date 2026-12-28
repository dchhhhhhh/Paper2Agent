"""A train-only section preference. Never discard a passage based on its heading."""
import math

ROLES = ("method", "experiment", "other")
CONSTANT = 10.


def require(condition, message):
    if not condition:
        raise ValueError(message)


def mass(topic, roles, scores, ids):
    """The sufficient statistics for adding a shared bias to logits in each section."""
    require(ids and len(scores) == len(roles) and all(map(math.isfinite, scores))
            and len(set(ids)) == len(ids) and all(0 <= j < len(scores) for j in ids), "Invalid evidence indices")
    probability = [0.]*3
    target = [0.]*3
    high = max(scores)
    for k, s in zip(roles, scores, strict=True):
        probability[ROLES.index(k)] += math.exp(s-high)
    for i in ids:
        target[ROLES.index(roles[i])] += 1./len(ids)
    total = math.fsum(probability)
    return [ROLES.index(topic), [s/total for s in probability], target]


def candidates(roles, scores, order, k=3):
    """Intra-section order is fixed. The first k of each group cover every possible top k."""
    n = len(roles)
    require(0 < k and sorted(order) == list(range(n)) and len(scores) == n > 0
            and all(map(math.isfinite, scores)) and all(scores[i] >= scores[j] for i,j in zip(order, order[1:])),
            "Missing or unsorted candidates")
    remaining, items = [k]*3, []
    for i in order:
        j = ROLES.index(roles[i])
        if remaining[j]:
            items.append([i, j, scores[i]])
            remaining[j] -= 1
    return items


def apply(items, bias, topic, k=3):
    require(len(bias) == 3 and all(math.isfinite(x) and abs(x) <= 100 for x in bias)
            and len({item[0] for item in items}) == len(items) > 0
            and all(type(i) is int and i >= 0 and type(j) is int and 0 <= j < 3 and math.isfinite(x)
                    for i, j, x in items) and topic in ROLES, "Bad ranker inputs")
    # Stable sorting keeps the same dense / lexical tie break as the original ranking.
    return [i for i, _, _ in sorted(items, key=lambda x: -(x[2]+bias[x[1]]))[:k]]


def rankings(items, topic, fit, k=3):
    target = ROLES.index(topic)
    whole = apply(items, [0.]*3, topic, k)
    hard = sorted(items, key=lambda row: row[1] != target) if target != 2 else items
    return dict(D=whole, H=[row[0] for row in hard[:k]],
                G=apply(items, fit["global"]["bias"], topic, k),
                E=apply(items, fit["groups"][target]["bias"], topic, k))
