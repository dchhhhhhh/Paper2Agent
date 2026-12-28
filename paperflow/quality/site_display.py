"""Expose validated observations, not model source, paths or credentials."""
from .dashboard import count, source


def summary(root):
    raw = source(root, "transfer/sites-results.json")
    if raw is None:
        return None
    from evidence.accuracy.transfer import internal_score, sites_score
    prior = sites_score.summarize(raw)
    if prior != source(root, "transfer/sites-summary.json"):
        raise ValueError("源代码定位计分不匹配")
    rows = []
    for task in sites_score.CHOSEN:
        before, after = raw["tasks"][task]["revisions"]
        a, b = before["conditions"]
        def affected(v):
            base = v["tests"][0]
            return len(base["tensors"]), count(base["count"], 100_000_000)
        if affected(a) != affected(b) or before["lines"] != sites_score.CHOSEN[task]:
            raise ValueError("两次输入的定位结果不匹配")
        tensors, coordinates = affected(a)
        rows.append(dict(task=task, lines=[count(line, 100_000) for line in before["lines"]],
                         after=after["status"] == "quiet", tensors=tensors, coordinates=coordinates))
    challenge = prior["groups"]["challenge"]
    result = dict(rows=rows, target=challenge["targets"], single=challenge["single"],
                  exact=challenge["exact"], held=challenge["held"], quiet=challenge["quiet"],
                  internal=None)
    readings = source(root, "transfer/internal-results.json")
    if readings is None:
        return result
    stats = internal_score.summarize(readings)
    if stats != source(root, "transfer/internal-summary.json"):
        raise ValueError("内部断路的补测结果不匹配")
    groups = stats["groups"]
    result["internal"] = dict(old=groups["historical"]["old"], new=groups["historical"]["new"],
                 past=groups["historical"]["targets"], extra=groups["historical"]["calls"],
                 pairs=stats["complete"]["new"], rows=[
                     {k:groups[name][k] for k in ("targets","old","new","quiet","n","held","wrong")}
                     | dict(name=name) for name in ("itransformer","dkd","simvp","tdgnn","all")])
    return result
