"""Cross-check the grouped weak-branch summaries before displaying any rates."""
from .dashboard import count, source


def require(valid):
    if not valid:
        raise ValueError("分项复查的两种写法或分组计数不一致")


def row(data, name, total):
    stat = data[name+"-fault"]
    prev, new = stat["before"], stat["after"]
    a, b = [count(item.get("exact", 0), total) for item in (prev, new)]
    for item, value in ((prev, a), (new, b)):
        require(set(item) <= {"exact", "inconclusive"} and
                count(item.get("inconclusive", 0), total) + value == total)
    require(len(stat["changes"]) == len(set(stat["changes"])) == b-a)
    for mode, outcome in (("correct", "quiet"), ("corner", "inconclusive")):
        ctrl = data[name+"-"+mode]
        require(ctrl["before"] == ctrl["after"] == {outcome: total//2} and not ctrl["changes"])
    return dict(name=name, old=a, now=b, pending=total-b, n=total)


def summary(folder):
    data = source(folder, "transfer/increment-summary.json")
    if data is None:
        return None
    combined = row(data, "network", 48)
    nets = [row(data, name, 24) for name in ("conv", "attention")]
    scales = [row(data, name, 16) for name in ("0.01", "1e-05", "1e-07")]
    for group in (nets, scales):
        for k in ("old", "now", "pending"):
            require(sum(x[k] for x in group) == combined[k])
        require(sorted(i for r in group for i in data[r["name"]+"-fault"]["changes"])
                == sorted(data["network-fault"]["changes"]))
    joint = data["grouped"]
    require(joint["total"] == 24 and joint["disagree"] == [0, 0]
            and [2*count(n, 24) for n in joint["both"]] == [combined["old"], combined["now"]])
    return dict(networks=nets+[combined], scales=scales, grouped=joint["both"],
                extra=count(data["network-fault"]["calls"], 20000))
