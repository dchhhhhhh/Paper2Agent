"""Recalculate raw, paired and stable outcomes from the fixed observations."""
from .assess import check_seal, measure
from .produce import HERE, PREV, TASKS, ROUNDS, BASELINE, STUDY, BLIND, PANELS, read_json, save
from .run import panel, result_path

TITLES = dict(regression="原始回归", holdout="上轮留出转回归", audit="上轮审核转回归",
              challenge="自动挑战", blind_a="新留出 A", blind_b="新留出 B")
NAMES = {"simvp":"SimVP", "tdgnn":"TDGNN-w"}


def aggregate(cases,stats):
    good = [k for k,v in cases.items() if v["label"]=="correct"]
    bad = [k for k,v in cases.items() if v["label"]=="incorrect"]
    base = next(iter(cases))
    def count(keys, status):
        return sum(r["status"][k]==status for k in keys for r in stats)
    def detected(k):
        return sum(bool(r["paired"][k]) for r in stats)
    return dict(correct=len(stats)*len(good),faulty=len(stats)*len(bad),
        accepted=count(good,"passed"),false_reject=count(good,"failed"),
        unclear_correct=count(good,"inconclusive"),
        false_accept=count(bad,"passed"),unclear_faulty=count(bad,"inconclusive"),
        raw_reject=count(bad,"failed"),errors=sum(r["errors"] for r in stats),
        hits=sum(r["hits"] for r in stats),per_draw=[r["hits"] for r in stats],
        with_passing_parent=sum(r["hits"] for r in stats if r["status"][base]=="passed"),
        stable_hits=sum(detected(k)==len(stats) for k in bad),
        stable_pass=sum(all(r["status"][k]=="passed" for r in stats) for k in good))


def summarize():
    out={}
    for task,choice in check_seal().items():
        ref="prev_"+read_json(PREV/"decisions"/(task+".json"))["selected"][-2:]
        best=choice["candidate"]
        groups={"previous":BASELINE, "updated":ROUNDS, "previous_choice":[ref],"choice":[best]}
        out[task]=dict(reference=ref,candidate=best,decision=choice["decision"],panels={})
        for stage in (*STUDY,*BLIND):
            cases,stamp,n=panel(task,stage)
            records={a:measure(task,stage,a) for a in (*BASELINE,*choice["pool"])}
            totals={name:aggregate(cases,[records[a] for a in arms]) for name,arms in groups.items()}
            out[task]["panels"][stage]=dict(stamp=stamp,version=n,cases=cases,totals=totals,results=records)
    return out


def record_link(task,stage,arm):
    if stage not in PANELS and arm in BASELINE:
        return f"../verification_upgrade/run/{stage}/{task}/new_{arm[-2:]}.json"
    return result_path(task,stage,arm).relative_to(HERE).as_posix()


def mark(record,key):
    if record["paired"].get(key):
        return "检"
    return {"passed":"过","failed":"拒","inconclusive":"待"}[record["status"][key]]


def matrix(data):
    lines=["# 每一份验证程序如何判断同一个实现","",
        "每格按生成顺序列出三轮。过表示放行，待表示证据不足，拒表示正确实现遭误拒或错例缺少配对证据，"
        "检表示同名检查在母版通过且在错例失败。最右列单独比较两次入选的程序。各表上方链接提供原始数值。",""]
    for t in TASKS:
        item=data[t]
        for stage in (*BLIND,*STUDY):
            row=item["panels"][stage]
            programs=row["results"]
            repairs=[k for k in programs if k.startswith("fix")]
            lines.extend([f"## {NAMES[t]} · {TITLES[stage]}","",
                " · ".join(f"[{a}]({record_link(t,stage,a)})" for a in programs),"",
                "| 样本 | 预期 | 差异 | 上轮 | 本轮初稿 | 修订（依次） | 两次入选 |",
                "| --- | --- | --- | --- | --- | --- | --- |"])
            for k,m in row["cases"].items():
                def show(arms):
                    return " ".join(mark(programs[a],k) for a in arms) or "—"
                label="正确" if m["label"]=="correct" else "错误"
                desc=m["description"].replace("|","／").replace("\n"," ")
                comp=show([item["reference"]])+" → "+show([item["candidate"]])
                fields=[k,label,desc,show(BASELINE),show(ROUNDS),show(repairs),comp]
                lines.append("| "+" | ".join(fields)+" |")
            lines.append("")
    return "\n".join(lines)


def inventory():
    from verification_planner import digest
    eligible=[p for name in ("run","products") for p in (HERE/name).rglob("*")
              if p.suffix in (".py",".json")]
    eligible.extend(HERE/name for name in ("inputs.json","policy.json","blind_commitments.json",
        "calls.json","sealed.json","summary.json","votes.json","MATRIX.md","SECONDARY.md"))
    return {p.relative_to(HERE).as_posix():digest(p) for p in sorted(eligible)}


if __name__=="__main__":
    from .consensus import compute
    result=summarize()
    save(HERE/"summary.json",result)
    save(HERE/"votes.json",compute(result))
    with (HERE/"MATRIX.md").open("x",encoding="utf8",newline="\n") as f:
        f.write(matrix(result))
    save(HERE/"records.json",inventory())
