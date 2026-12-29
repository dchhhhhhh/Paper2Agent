"""Read-only, typed projection of registered study artifacts. Never expose arbitrary files."""
from __future__ import annotations

import json
import math
from pathlib import Path

from ..catalog import ROOT, sha

ARCHIVE = ROOT/"evidence/accuracy"
CONFIGS = ((32,"constant"),(32,"late"),(128,"constant"),(128,"late"),(256,"late"))


def number(value, low=0, high=1e12):
    if type(value) in (int,float) and math.isfinite(value) and low<=value<=high:
        return value
    raise ValueError("实验摘要有无效数值")


def count(value,limit):
    if type(value) is int and 0<=value<=limit:
        return value
    raise ValueError("实验记录的计数超出范围")


def source(base, relative):
    path = base/relative
    if not path.is_file():
        return None
    if (path.is_symlink() or not path.resolve().is_relative_to(base.resolve())
            or path.stat().st_size>2_000_000):
        raise ValueError("实验文件超出可显示范围")
    try:
        return json.loads(path.read_bytes())
    except (OSError,ValueError) as exc:
        raise ValueError("实验记录正在更新或需要检修") from exc


def finished(root,folder):
    rows = source(root,folder+"/verified.json")
    if rows is None:
        return None
    plan = source(root,folder+"/plan.json")
    if (not plan or rows["status"]!="verified" or rows["test_used_for_selection"] is not False
            or plan["test_used_for_selection"] is not False or rows["plan"] != sha(root/folder/"plan.json")):
        raise ValueError("测试记录与提前固定的配置不一致")
    return rows,plan


def interval(bounds):
    if not isinstance(bounds,list) or len(bounds)!=2 or bounds[0]>bounds[1]:
        raise ValueError("缺少完整的重采样区间")
    return [number(x,-1e6,1e6) for x in bounds]


def classification_pairs(base,doc,extra):
    record=source(base,"paired.json")
    if record is None:
        return []
    if (record["scores"]!=[sha(base/t/"verified.json") for t in ("test","flip")]
            or record["protocol"]!=sha(ARCHIVE/"PAIRS.md")):
        raise ValueError("分类分组数据与测试结果不匹配")
    rows=[]
    for tag in ("A->B","B->C","A->C","C->flip-C"):
        item=record["comparisons"][tag]
        scores=item["pairs"]
        expected=doc["pairs"][tag] if tag in doc["pairs"] else extra["scores"]["C"]["pairs"]
        by=[count(item["classes"][k],100) for k in ("better","tied","worse")]
        if (scores!=expected or sum(by)!=100 or sum(count(scores[k],10000) for k in
                ("both_right","both_wrong","gained","lost"))!=10000 or
                scores["delta_pp"]!=(scores["gained"]-scores["lost"])/100):
            raise ValueError("分类改进与退步计数不符")
        rows.append(dict(tag=tag,delta=number(scores["delta_pp"],-100,100),
                         gain=scores["gained"],loss=scores["lost"],classes=by,
                         bounds=interval(item["interval_pp"])))
    return rows


def forecast_pairs(root,results,summary):
    record=source(root,"traffic/paired.json")
    if record is None:
        return []
    if (len(results)!=3 or not summary or record["sources"]!=
            [sha(root/f"traffic/test-{s}/verified.json") for s in (2026,2027,2028)] +
            [sha(root/"traffic/ensemble/verified.json")] or record["policy"]!=sha(ARCHIVE/"PAIRS.md")):
        raise ValueError("分段计分与预测结果不匹配")
    deltas=[r["baseline"]-r["selected"] for r in results]
    value=summary["scores"]
    gains=[*deltas,(deltas[1]+deltas[2])/2,sum(r["selected"] for r in results)/3-value["selected"],
           value["baseline"]-value["selected"],value["selected"]-value["corrected"]]
    tags=("2026","2027","2028","confirmation","average-selected","ensemble","correction")
    rows=[]
    for tag,gain in zip(tags,gains,strict=True):
        item=record["comparisons"][tag]
        rates=[count(item["origins"][k],3413) for k in ("better","tied","worse")]
        if sum(rates)!=3413 or abs(number(item["mean_gain"],-1e6,1e6)-gain)>1.e-10:
            raise ValueError("误差差值与全量窗口不符")
        rows.append(dict(tag=tag,delta=gain,origins=rates,bounds=interval(item["intervals"]["168"])))
    return rows


def readout(root, results):
    """Keep the extra head fit separate from the model originally selected by validation."""
    folder = root/"traffic/readout"
    seeds = (2026,2027,2028)
    fits = []
    policy = sha(ARCHIVE/"READOUT.md")
    for seed in seeds:
        d = folder/str(seed)
        fit = source(d, "fit.json")
        if not fit:
            continue
        cfg = source(d, "inputs.json")
        best = fit["selected"]
        dev = seed == 2026
        if (not cfg or cfg["policy"] != policy or cfg["seed"] != seed
                or cfg["fit_split"] != "train" or cfg["test_used_for_selection"] is not False
                or cfg["selection"] != "validation_2026" or fit["inputs"] != sha(d/"inputs.json")
                or cfg["plan"]["selection_sha256"] != sha(root/"traffic/selection.json")
                or cfg["transfer"] != (None if dev else sha(folder/"2026/fit.json"))
                or not dev and (not fits or fits[0]["seed"] != 2026)
                or cfg["grid"] != ([.001,.01,.1,1.] if dev else [fits[0]["strength"]])
                or [r["strength"] for r in fit["trials"]] != cfg["grid"]
                or best != min(fit["trials"],key=lambda r:(number(r["val"]),-number(r["strength"])))
                or abs(fit["baseline"]["val"]-cfg["plan"]["arms"]["selected"]["val_mse"]) > 1e-10):
            raise ValueError("输出层试验与固定的训练和验证范围不符")
        fits.append(dict(seed=seed,strength=number(best["strength"]),before=number(fit["baseline"]["val"]),
                         after=number(best["val"])))
    paired = source(folder,"paired.json")
    errors = []
    if paired:
        plan = source(folder,"test-plan.json")
        if (not plan or len(fits)!=3 or [r["seed"] for r in results]!=list(seeds)
                or plan["policy"]!=policy or plan["test_used_for_selection"] is not False
                or plan["fits"]!=[sha(folder/str(s)/"fit.json") for s in seeds]
                or paired["policy"]!=sha(ARCHIVE/"PAIRS.md")
                or paired["sources"]!=[sha(folder/str(s)/"verified.json") for s in seeds]):
            raise ValueError("输出层配对记录与预测源文件不符")
        for i,key in enumerate(("2026","2027","2028","confirmation")):
            if i<3:
                s=seeds[i]
                d=folder/key
                data=source(d,"verified.json")
                if (not data or data["registration"]!=sha(folder/"test-plan.json")
                        or data["seed"]!=s or data["status"]!="verified"
                        or data["baseline"]!=sha(root/f"traffic/test-{s}/verified.json")
                        or data["audit"]["truth_elementwise_exact"] is not True
                        or data["predictions"]!=sha(d/"predictions.json")
                        or source(d,"predictions.json")["baseline_equal"] is not True
                        or data["elements"]!=282432576 or number(data["discrepancy"])>1e-11):
                    raise ValueError("输出层复核不完整")
                before,after=results[i]["selected"], number(data["recalculated_mse"])
            else:
                before,after=[(errors[1][k]+errors[2][k])/2 for k in ("before","after")]
            row=paired["comparisons"][key]
            if abs(number(row["mean_gain"],-100,100)-(before-after))>1e-10:
                raise ValueError("输出层改变量不一致")
            changes=[count(row["origins"][name],3413) for name in ("better","tied","worse")]
            if sum(changes)!=3413:
                raise ValueError("输出层重拟合的测试起点计数有误")
            errors.append(dict(tag=key,before=before,after=after,bounds=interval(row["intervals"]["168"]),
                               origins=changes))
    return dict(fits=fits,tests=errors)


def sensors(root):
    doc=source(root,"traffic/sensors.json")
    if not doc:
        return []
    if (doc["seeds"]!=[2027,2028] or doc["kind"]!="post_hoc" or doc["sources"]!=[
            sha(root/f"traffic/test-{k}/verified.json") for k in (2027,2028)]
            or doc["analysis"]!=sha(ARCHIVE/"traffic/sensors.py")):
        raise ValueError("传感器统计与实验记录不匹配")
    rows=[]
    for metric in ("mse","mae"):
        by=doc["summary"][metric]
        both=[]
        means=[]
        for seed in ("2027","2028"):
            record=source(root,f"traffic/test-{seed}/verified.json")
            a,b=[[number(x) for x in doc["values"][seed][style][metric]] for style in ("baseline","selected")]
            if (len(a)!=862 or len(b)!=862 or record["status"]!="verified" or
                    metric=="mse" and any(abs(math.fsum(raw)/862-record["scores"][key]["recalculated_mse"])>1e-10
                                          for key,raw in (("baseline",a),("selected",b)))):
                raise ValueError("传感器明细与总体误差不符")
            both.append([x-y for x,y in zip(a,b)])
            means.append([math.fsum(x)/862 for x in (a,b)])
        scores=[sum(x)/2 for x in zip(*means)]
        better=sum(min(pair)>0 for pair in zip(*both))
        worse=sum(max(pair)<0 for pair in zip(*both))
        if (by["n"]!=862 or better!=by["both_better"] or worse!=by["both_worse"] or
                any(abs(number(by[k])-s)>1e-10 for k,s in zip(("baseline","selected"),scores))):
            raise ValueError("配对传感器计分不符")
        rows.append(dict(metric=metric,before=scores[0],after=scores[1],better=better,worse=worse))
    return rows


def single_run(root):
    base=root/"traffic-one"
    study=source(base,"single.json")
    gate=source(base,"gate-256.json")
    admission=source(base,"admission.json")
    folder=base/"s2026-d256-late"
    history=source(folder,"validation.json") or []
    test=source(base,"test/verified.json")
    refined=source(base,"refinement/verified.json")
    if not (study and gate and admission):
        if history or test or refined:
            raise ValueError("单模型复跑缺少准入依据")
        return None
    proof=admission["evidence"]
    if (admission["setup"]!=sha(base/"single.json") or admission["parent"]!=study["original_permit"]
            or proof["digest"]!=sha(base/"gate-256.json") or proof["model"]!=study["model"]
            or proof["status"]!="passed" or study["test_used_for_selection"] is not False
            or (study["width"],study["flat"],study["mode"],study["seed"])!=(256,6,"ema",2026)
            or len(history)>10 or proof["checks"]!=18 or proof["control"]!=8 or len(gate["gradients"])!=2):
        raise ValueError("单模型复跑的准入条件不同")
    for i,item in enumerate(history,1):
        if (item["epoch"]!=i or item["train_windows"]!=12089 or item["ema"]["windows"]!=1661
                or item["raw"]["windows"]!=1661):
            raise ValueError("训练或验证窗口数有误")
    result=dict(epochs=len(history),val=min((number(h["ema"]["mse"]) for h in history),default=None))
    if admission["parent"]==sha(ARCHIVE/"paths-v2/traffic/permit.json"):
        result["repaired"]=True
    if not test:
        if refined:
            raise ValueError("缺少单模型测试记录")
        return result
    frozen=source(folder,"frozen.json")
    plan=source(base,"test/plan.json")
    row=test["score"]
    if (len(history)!=10 or frozen["history"]!=sha(folder/"validation.json")
            or frozen["study"]!=sha(folder/"study.json") or plan["admission"]!=sha(base/"admission.json")
            or plan["test_used_for_selection"] is not False or test["plan"]!=sha(base/"test/plan.json")
            or test["status"]!="verified" or not test["audit"]["truth_elementwise_exact"]
            or row["elements"]!=282432576 or row["forecast_windows"]!=3413 or number(row["discrepancy"])>1e-11
            or plan["arms"]["selected"]["checkpoint"]!=frozen["best"]["ema"]["sha256"]
            or row["by_window_sha256"]!=sha(base/"test/selected-by-window.npy")):
        raise ValueError("单模型重放不完整")
    result["mse"]=number(row["recalculated_mse"])
    previous=source(root,"traffic/test-2026/verified.json")
    if previous and previous["status"]=="verified":
        result["same"]=row["predictions_sha256"]==previous["scores"]["selected"]["predictions_sha256"]
    if refined:
        dest=base/"refinement"
        data=refined["score"]
        fit=source(dest,"fit.json")
        inputs=source(dest,"inputs.json")
        if (refined["original"]!=sha(base/"test/verified.json") or refined["fit"]!=sha(dest/"fit.json")
                or refined["predictions"]!=sha(dest/"predictions.json") or refined["status"]!="verified"
                or not refined["audit"]["truth_elementwise_exact"] or fit["inputs"]!=sha(dest/"inputs.json")
                or inputs["original"]!=plan["arms"]["selected"] or inputs["regularization"]!=.01
                or inputs["fit_split"]!="train" or inputs["test_used_for_selection"] is not False
                or data["baseline_equal"] is not True or data["elements"]!=282432576
                or data["forecast_windows"]!=3413 or number(data["discrepancy"])>1e-11
                or data["by_window_sha256"]!=sha(dest/"refit-by-window.npy")):
            raise ValueError("单模型输出层修正记录与原预测不一致")
        result["refit"]=number(data["recalculated_mse"])
    return result


def traffic(root):
    from .last_four_display import last_four
    rows = []
    for seed in (2026,2027,2028):
        for width,schedule in CONFIGS:
            folder = f"traffic/s{seed}-d{width}-{schedule}"
            config = source(root,folder+"/study.json")
            if config is None:
                continue
            curve = source(root,folder+"/validation.json") or []
            final = source(root,folder+"/frozen.json")
            if final and (final["history"]!=sha(root/folder/"validation.json") or
                          final["study"]!=sha(root/folder/"study.json") or len(curve)!=10):
                raise ValueError("已冻结的验证曲线发生变化")
            rows.append(dict(seed=seed,width=width,schedule=schedule,frozen=bool(final),
                             raw=[number(e["raw"]["mse"]) for e in curve],
                             ema=[number(e["ema"]["mse"]) for e in curve]))
    picked = source(root,"traffic/selection.json")
    winner = None
    if picked:
        x = picked["winner"]
        if (x["width"] not in (32,128,256) or x["mode"] not in ("raw","ema") or x["flat"] not in (6,10)
                or picked["selection"]!="validation_only"):
            raise ValueError("未登记的筛选方式")
        winner = dict(width=x["width"],schedule="late" if x["flat"]==6 else "constant",
                      mode=x["mode"],epoch=number(x["epoch"],1,10),value=number(x["val_mse"]))
    results = []
    for seed in (2026,2027,2028):
        complete = finished(root,f"traffic/test-{seed}")
        if not complete:
            continue
        doc,plan = complete
        if (not winner or plan["selection_sha256"]!=sha(root/"traffic/selection.json") or doc["seed"]!=seed
                or not doc["audit"]["truth_elementwise_exact"] or any(
                    item["elements"]!=282432576 or item["discrepancy"]>1e-11
                    for item in doc["scores"].values())):
            raise ValueError("预测核验记录不完整")
        if set(doc["scores"])!={"baseline","selected"} or any(len(s["per_24h"])!=4 for s in doc["scores"].values()):
            raise ValueError("缺少分段误差")
        results.append(dict(seed=seed,baseline=number(doc["scores"]["baseline"]["recalculated_mse"]),
                            selected=number(doc["scores"]["selected"]["recalculated_mse"]),
                            bands={k:[number(x) for x in doc["scores"][k]["per_24h"]] for k in ("baseline","selected")},
                            better=count(doc["pairs"]["better_origins"],3413)))
    extra=source(root,"traffic/ensemble/verified.json")
    summary=None
    if extra is not None:
        folder=root/"traffic/ensemble"
        plan=source(folder,"test-plan.json")
        if (len(results)!=3 or not plan or extra["status"]!="verified" or
                extra["plan"]!=sha(folder/"test-plan.json") or plan["validation"]!=sha(folder/"calibration.json") or
                plan["seeds"]!=[sha(root/f"traffic/test-{s}/verified.json") for s in (2026,2027,2028)] or
                plan["test_used_for_selection"] is not False or not extra["audit"]["truth_elementwise_exact"]):
            raise ValueError("组合预测与已核验预测不匹配")
        summary=dict(scale=number(extra["scale"],0,1),
                     scores={k:number(extra["scores"][k]["mse"]) for k in ("baseline","selected","corrected")})
    return dict(curves=rows,winner=winner,results=results,ensemble=summary,sensors=sensors(root),single=single_run(root),
                pairs=forecast_pairs(root,results,summary),readout=readout(root,results),end=last_four(root,rows))


def budget(root, results, endpoint=24):
    """Do not expose an arm as a gain before both measured schedules have been matched."""
    folder=root/("dkd/budget" if endpoint==24 else "dkd/horizon")
    policy="BUDGET.md" if endpoint==24 else "HORIZON.md"
    record=source(folder,"paired.json")
    if not record:
        return None
    keys=("flat","linear")
    plan=source(folder,"test-plan.json")
    if (not plan or not results or results[-1]["epoch"]!=20 or plan["test_used_for_selection"] is not False
            or record["policy"]!=sha(ARCHIVE/policy) or record["policy"]!=plan["policy"]
            or record["pairs"]!=sha(ARCHIVE/"PAIRS.md") or record["plan"]!=sha(folder/"test-plan.json")
            or plan["plans"]!=[sha(folder/k/"test/plan.json") for k in keys]
            or record["sources"]!=[sha(root/"dkd/at-20/test/verified.json")]+[
                sha(folder/k/t/"verified.json") for k in keys for t in ("test","flip")]):
        raise ValueError("补充分类结果与预先固定的计划不符")
    scores={"warmup-A":results[-1]["A"]}
    for key in keys:
        source_dir=folder/key
        frozen=source(source_dir,"freeze.json")
        spec=source(source_dir,"study.json")
        config=source(source_dir,"test/plan.json")
        if (not frozen or not spec or not config or spec["arm"]!=key or config["arm"]!=key or
                spec["warmup"]!=sha(root/"dkd/at-20/freeze.json") or spec["policy"]!=record["policy"]
                or frozen["study"]!=sha(source_dir/"study.json") or frozen["updates"]!=3128
                or frozen["teacher_unchanged"] is not True or config["freeze"]!=sha(source_dir/"freeze.json")):
            raise ValueError("追加训练与原始权重不一致")
        for subset,items in (("test","ABC"),("flip","C")):
            measured=source(source_dir,subset+"/verified.json")
            if (not measured or measured["epoch"]!=endpoint or measured["status"]!="verified"
                    or measured["plan"]!=sha(source_dir/subset/"plan.json")):
                raise ValueError(f"第 {endpoint} 轮记录不完整")
            for item in items:
                row=measured["scores"][item]
                label=key+"-"+(item if subset=="test" else "flip")
                if row["count"]!=10000 or row["replay_rows"]!=10000 or row["hits"]/100!=row["top1"]:
                    raise ValueError("分类重放计数不符")
                scores[label]=count(row["hits"],10000)/100
    if scores!=record["top1"]:
        raise ValueError("配对分类准确率不同")
    pairs=[]
    for tag in ("flat-A->linear-A","flat-B->linear-B","flat-C->linear-C",
                "warmup-A->flat-A","warmup-A->linear-A","flat-C->flat-flip",
                "linear-C->linear-flip","flat-flip->linear-flip"):
        left,right=tag.split("->")
        data=record["comparisons"][tag]
        stats=data["pairs"]
        gain,loss=[count(stats[name],10000) for name in ("gained","lost")]
        both=count(stats["both_right"],10000)
        if (both+gain+loss+count(stats["both_wrong"],10000)!=10000
                or (gain-loss)/100!=stats["delta_pp"] or scores[left]!=(both+loss)/100
                or scores[right]!=(both+gain)/100):
            raise ValueError("配对分类计数未对齐")
        pairs.append(dict(tag=tag,delta=(gain-loss)/100,gain=gain,loss=loss,
                          bounds=interval(data["interval_pp"])))
    return dict(scores=scores,pairs=pairs)


def continuation(root, extended=False):
    """Display only committed checkpoints. The last partial batch has 16 images."""
    arms=[]
    phases=(("plateau",24,44),("flat",44,48),("linear",44,48)) if extended else (
            ("flat",20,24),("linear",20,24))
    policy="HORIZON.md" if extended else "BUDGET.md"
    for name,start,end in phases:
        folder=root/("dkd/horizon" if extended else "dkd/budget")/name
        study=source(folder,"study.json")
        last=source(folder,"progress.json")
        frozen=source(folder,"freeze.json")
        if last is None and frozen is None:
            continue
        total=(end-start)*782
        if (not study or study.get("arm")!=name or study.get("total_updates")!=total or
                study.get("test_used_for_selection") is not False or
                study.get("policy")!=sha(ARCHIVE/policy) or
                study.get("warmup")!=sha(root/"dkd/at-20/freeze.json")):
            raise ValueError("追加训练的初始状态或计划不同")
        if extended:
            parent=root/("dkd/budget/flat" if start==24 else "dkd/horizon/plateau")
            prior=source(parent,"freeze.json")
            if (not prior or study["fork"]!=sha(parent/"freeze.json") or prior["epoch"]!=start
                    or study["start_epoch"]!=start or study["end_epoch"]!=end
                    or study["start_student"]!=prior["raw_snapshot"] or study["start_average"]!=prior["ema_snapshot"]
                    or study["checkpoint"]!=prior["checkpoint"] or study["momentum"]!=prior["momentum"]
                    or study["rng"]!=prior["rng"] or prior["teacher_unchanged"] is not True):
                raise ValueError("长程训练的共同起点不匹配")
        steps=count(last.get("updates"),total) if last is not None else 0
        if last is not None:
            expected=.05*(3129-steps)/3128 if name=="linear" else .05
            samples=64*(steps%782) if steps%782 else 50000
            if (steps==0 or last["epoch"]!=start+1+(steps-1)//782 or last["samples"]!=samples
                    or not math.isclose(number(last["lr"],0,.05),expected,rel_tol=1e-12)):
                raise ValueError("追加训练的保存步数与学习率不一致")
        if frozen is not None:
            if (frozen["study"]!=sha(folder/"study.json") or frozen["updates"]!=total
                    or frozen["teacher_unchanged"] is not True or frozen["epoch"]!=end
                    or not last or steps!=total or frozen["checkpoint"]!=last["sha256"]):
                raise ValueError("补充权重与进度不匹配")
        item=dict(arm=name,updates=steps,frozen=bool(frozen))
        if extended:
            item.update(start=start,end=end,total=total)
        arms.append(item)
    return arms


def duration(root, short, long):
    """Check public marginals against each joint table before showing an interaction."""
    report=source(root,"dkd/horizon/comparison.json")
    if report is None:
        return None
    columns=["24-flat","24-linear","48-flat","48-linear"]
    if (not short or not long or report["policy"]!=sha(ARCHIVE/"HORIZON.md") or
            report["pairs"]!=sha(ARCHIVE/"PAIRS.md") or report["joint_bits"]!=columns
            or report["primary"]!="A/duration_linear" or report["sources"]!=[
            sha(root/"dkd"/phase/"paired.json") for phase in ("budget","horizon")]):
        raise ValueError("双时长对照与来源不符")
    rows=[]
    for key in ("A","B","C","flip"):
        view=report["views"][key]
        top=[number(view["top1"][label],0,100) for label in columns]
        data=view["data"]
        if (top!=[item["scores"][arm+"-"+key] for item in (short,long) for arm in ("flat","linear")]
                or len(data)!=100 or any(len(row)!=16 or sum(count(x,100) for x in row)!=100 for row in data)):
            raise ValueError("四种条件的分类计数不同")
        counts=[sum(row[q] for row in data) for q in range(16)]
        hits=[sum(v for q,v in enumerate(counts) if q&(1<<i)) for i in range(4)]
        if [x/100 for x in hits]!=top:
            raise ValueError("分类总数不符合原记录")
        row=dict(view=key,top1=top)
        for i,j,label in ((1,3,"duration_linear"),(0,2,"duration_flat"),(0,1,"schedule_24"),(2,3,"schedule_48")):
            obs=view["contrasts"][label]
            gained=sum(v for q,v in enumerate(counts) if not q&(1<<i) and q&(1<<j))
            lost=hits[i]+gained-hits[j]
            both=hits[j]-gained
            if obs["pairs"]!=dict(both_right=both,both_wrong=10000-both-gained-lost,
                                   gained=gained,lost=lost,delta_pp=(gained-lost)/100):
                raise ValueError("双时长配对变化不一致")
            row[label]=dict(delta=(gained-lost)/100,gain=gained,loss=lost,bounds=interval(obs["interval_pp"]))
        interaction=view["interaction"]
        hist=[0]*5
        for q,v in enumerate(counts):
            bits=[(q>>i)&1 for i in range(4)]
            hist[2+bits[3]-bits[2]-bits[1]+bits[0]]+=v
        delta=(hits[3]-hits[2]-hits[1]+hits[0])/100
        if hist!=interaction["counts"] or interaction["delta_pp"]!=delta:
            raise ValueError("训练时长与末段安排的交互结果不符")
        row["interaction"]=dict(delta=delta,bounds=interval(interaction["interval_pp"]))
        rows.append(row)
    return rows


def dkd(root):
    from .supplement_display import teacher_results
    from .comparison_display import classifier, deliveries
    from .order_display import order_effect
    from .mirror_display import projection as reflection
    from .length_display import projection as length_study
    done = source(root,"dkd/finished.json")
    state = done or source(root,"dkd/progress.json") or {}
    curve=[]
    for e in range(1,21):
        entry=source(root,f"dkd/epoch-{e:02d}.json")
        if not entry:
            break
        if (entry["epoch"]!=e or entry["updates"]!=782*e or entry["train_samples"]!=50000
                or entry["teacher_unchanged"] is not True):
            raise ValueError("分类训练记录不完整")
        curve.append(number(entry["train_top1_percent"],0,100))
    results = []
    for epoch in (5,20):
        complete = finished(root,f"dkd/at-{epoch:02d}/test")
        if complete:
            doc,plan = complete
            if (plan["epoch"]!=epoch or doc["epoch"]!=epoch or any(
                    number(v["hits"],0,10000)/100!=v["top1"] or v["count"]!=10000 or v["replay_rows"]!=10000
                    for v in doc["scores"].values())):
                raise ValueError("分类核验记录不完整")
            pair = doc["pairs"]["B->C"]
            row=dict(epoch=epoch, **{k:number(doc["scores"][k]["top1"],0,100) for k in "ABC"},
                     gained=count(pair["gained"],10000),lost=count(pair["lost"],10000))
            if abs(row["C"]-row["B"]-(row["gained"]-row["lost"])/100)>1e-10:
                raise ValueError("分类配对计数不一致")
            extra=source(root,f"dkd/at-{epoch:02d}/flip/verified.json")
            if extra:
                base=root/f"dkd/at-{epoch:02d}"
                fp=source(base,"flip/plan.json")
                if (not fp or extra["plan"]!=sha(base/"flip/plan.json") or extra["status"]!="verified"
                        or fp["test_used_for_selection"] is not False or fp["original"]!=sha(base/"test/verified.json")
                        or extra["epoch"]!=fp["epoch"] or fp["epoch"]!=epoch or any(s["count"]!=10000 or
                        s["replay_rows"]!=10000 or s["original"]!=doc["scores"][k]["hits"] or
                        s["hits"]/100!=s["top1"] for k,s in extra["scores"].items())):
                    raise ValueError("翻转对照与指定权重的记录不匹配")
                row["flip"]={k:number(extra["scores"][k]["top1"],0,100) for k in "ABC"}
                row["pairs"]=classification_pairs(base,doc,extra)
            results.append(row)
    short=budget(root,results)
    long=budget(root,results,48)
    return dict(updates=count(state.get("updates",len(curve)*782),15640),complete=bool(done),results=results,
                curve=curve,budget=short,continuation=continuation(root),extension=continuation(root,True),
                extended=long,duration=duration(root,short,long),heads=classifier(root),
                students=deliveries(root,short,long),orders=order_effect(root),reflection=reflection(root),
                lengthStudy=length_study(root),teacher=teacher_results(root, ARCHIVE))


def direction_results(base):
    """A new intervention with separate historical, single- and double-fault counts."""
    result = []
    for file, categories, controls in (
            ("archive", (("all",64),), 32),
            ("fresh", (("all",138),("single",120),("double",18)),48)):
        data=source(base,"transfer/aligned-"+file+"-summary.json")
        if not data:
            continue
        group=[]
        for key,n in categories:
            faults=data[key]["fault"]
            rows={}
            for arm in "FRG":
                record=faults[arm]
                fields=("correct","partial","wrong","failed","inconclusive","passed","triggered","inactive")
                row={f:count(record.get(f,0),n) for f in fields}
                row["extra"]=count(record.get("extra",0),30*row["triggered"])
                if (record["n"]!=n or sum(row[f] for f in ("failed","passed","inconclusive"))!=n or
                        sum(row[f] for f in ("correct","wrong","partial"))>row["failed"]):
                    raise ValueError("方向对照的定位计数不一致")
                rows[arm]=row
            if (rows["R"]["extra"]!=rows["G"]["extra"] or rows["R"]["triggered"]!=rows["G"]["triggered"]
                    or rows["F"]["extra"]!=0 or rows["F"]["triggered"]!=0):
                raise ValueError("方向对照的附加次数不一致")
            for k in "FR":
                gap=rows["G"]["correct"]-rows[k]["correct"]
                if gap!=faults["difference"]["G_minus_"+k]:
                    raise ValueError("方向对照的配对差值不一致")
            group.append(dict(key=key,n=n,**rows))
        if len(group)>1:
            for arm in "FRG":
                for metric,value in group[0][arm].items():
                    if value!=sum(item[arm][metric] for item in group[1:]):
                        raise ValueError("方向对照的单处和双处合计不一致")
        normal={}
        for arm in "FRG":
            row=data["all"]["control"][arm]
            normal[arm]=count(row.get("passed",0),controls)
            if (row["n"]!=controls or normal[arm]!=row["correct"] or
                    sum(count(row.get(k,0),controls) for k in ("passed","failed","inconclusive"))!=controls):
                raise ValueError("方向对照的正常样本计数不一致")
        result.append(dict(historical=file=="archive",rows=group,normal=normal,controls=controls))
    return result


def coverage_results(base):
    """Do not pool nested regressions into a new denominator."""
    panels={}
    for tag,n,clean in (("sweep-fresh",69,24),("sweep-archive",138,48),
                        ("zero-archive",69,24),("zero-fresh",16,16)):
        data=source(base,"transfer/"+tag+"-summary.json")
        if not data:
            continue
        def summarize(row,k,expected,fault):
            raw=row[k]
            fields={f:count(raw.get(f,0),expected) for f in
                    ("n","correct","failed","inconclusive","passed","wrong","partial","inactive")}
            if (fields["n"]!=expected or sum(fields[z] for z in ("failed","passed","inconclusive"))!=expected
                    or (fault and fields["correct"]+fields["partial"]+fields["wrong"]>fields["failed"])
                    or (not fault and fields["correct"]!=fields["passed"])):
                raise ValueError("逐张量对照计数不完整")
            return fields
        extension=tag.startswith("zero")
        left,right=("before","after") if extension else ("G","H")
        total=data["all"]
        a=summarize(total["fault"],left,n,True)
        b=summarize(total["fault"],right,n,True)
        c=summarize(total["control"],right,clean,False)
        if b["correct"]<a["correct"] or b["passed"]>a["passed"]:
            raise ValueError("逐张量复查覆盖了先前结论")
        key="scan" if extension else right
        extra={k:sum(count(total[z][key][k],10000000) for z in ("fault","control"))
               for k in ("probes","forwards")}
        entry=dict(before=a,after=b,clean=c,**extra)
        if tag=="sweep-fresh":
            entry["rows"]=[]
            for model,size in (("itransformer",18),("dkd",15),("simvp",18),("tdgnn",18)):
                row=data[model]
                entry["rows"].append(dict(model=model,before=summarize(row["fault"],left,size,True),
                        after=summarize(row["fault"],right,size,True),clean=summarize(row["control"],right,6,False)))
            for stat in ("before","after","clean"):
                for field,value in entry[stat].items():
                    if sum(item[stat][field] for item in entry["rows"])!=value:
                        raise ValueError("逐张量分组和合计不符")
        if tag=="zero-fresh":
            for trial in ("cancel","half"):
                boundary=total[trial]["scan"]
                value={k:count(boundary.get(k,0),16) for k in ("n","quiet","failed","inconclusive","inactive")}
                if value["n"]!=16 or value["quiet"]+value["failed"]+value["inconclusive"]!=16:
                    raise ValueError("零梯度边界对照不完整")
                entry[trial]=value
        panels[tag]=entry
    if ("sweep-fresh" in panels and "zero-archive" in panels
            and panels["sweep-fresh"]["after"]!=panels["zero-archive"]["before"]):
        raise ValueError("零坐标历史条件和逐张量诊断不一致")
    return panels


def locations(base, live):
    doc = source(base, "diagnosis-v5/summary.json")
    if doc is None:
        return []
    for key, version in (("prior", 4), ("current", 5)):
        artifact = base/f"diagnosis-v{version}/delta.json.gz"
        if (not artifact.is_file() or artifact.is_symlink()
                or not artifact.resolve().is_relative_to(base.resolve())
                or artifact.stat().st_size > 2_000_000 or doc[key] != sha(artifact)):
            raise ValueError("诊断摘要与测量来源不符")
    if set(doc["tasks"]) != {t["task"] for t in live}:
        raise ValueError("缺少任务定位记录")
    rows = []
    for task in live:
        points = []
        for case, previous in zip(doc["tasks"][task["task"]], task["steps"], strict=True):
            candidates = None if case["suspected"] is None else count(case["suspected"], 256)
            before, after = (count(case[key], 4) for key in ("prior", "confirmed"))
            alarm = case["zero"]
            if (alarm not in ("quiet", "failed", "inconclusive")
                    or case["status"] != previous["status"]
                    or (after > 0 and case["status"] != "failed")
                    or (before and before != after)
                    or (not before and (after > 0) != (alarm == "failed"))):
                raise ValueError("零坐标复查的定位记录不一致")
            points.append(dict(before=before, after=after, leads=candidates, alarm=alarm,
                               probes=count(case["probes"], 1536), forwards=count(case["forwards"], 20000)))
        rows.append(dict(task=task["task"], points=points))
    return rows


def transfers():
    from .supplement_display import directions, unit_summary, shape_summary
    from .comparison_display import coordinates,examples
    from .increment_display import summary as increments_summary
    from .site_display import summary as site_summary
    from .trace_display import summary as precision_summary
    confirmed=source(ARCHIVE,"transfer/confirm-summary.json")
    balanced=source(ARCHIVE,"transfer/balanced-summary.json")
    def counts(s,n):
        if s["n"]!=n or sum(s.get(k,0) for k in ("failed","inconclusive","passed"))!=n:
            raise ValueError("诊断计分缺失")
        return {k:count(s.get(k,0),n) for k in ("n","exact","failed","inconclusive","passed","wrong")}
    trials=[]
    if confirmed:
        for kind,n in (("control",24),("one",72),("two",18)):
            trials.append(dict(kind=kind,**{k:counts(confirmed["all"][kind][k],n) for k in "BC"}))
    rows=[]
    if balanced:
        for key,n in (("itransformer",24),("dkd",20),("simvp",24),("tdgnn",24),("all",92)):
            rows.append(dict(key=key,**{k:counts(balanced[key]["fault"][k],n) for k in "CD"},
                  controls={k:counts(balanced[key]["control"][k],16 if key=="all" else 4) for k in "CD"}))
    live=[]
    for task in ("traffic-reconnect","dkd-reconnect","traffic-repair","dkd-recovery"):
        doc=source(ARCHIVE,"diagnosis-v2/"+task+".json")
        if doc:
            if (doc["training_authorized_by_this_check"] is not False or doc["task"]!=task or
                    len(doc["revisions"])!=2 or any(x["status"] not in ("passed","failed","inconclusive")
                    or x["earlier_gate"] not in ("repair","pass","hold") for x in doc["revisions"])):
                raise ValueError("复现任务诊断不可用")
            live.append(dict(task=task,steps=[dict(status=x["status"],gate=x["earlier_gate"]) for x in doc["revisions"]]))
    isolation=[]
    for key,n,clean in (("isolation-old",92,16),("isolation",125,20)):
        data=source(ARCHIVE,"transfer/"+key+"-summary.json")
        if not data:
            continue
        outcomes=data["all"]["fault"]
        stats={m:counts(outcomes[m],n) for m in "CDE"}
        if any(t["exact"]>t["failed"] for t in stats.values()):
            raise ValueError("定位次数超过发现次数")
        cross=outcomes["E-D"]
        gain,loss=[count(cross.get(v,0),n) for v in ("gain","loss")]
        if gain-loss!=stats["E"]["exact"]-stats["D"]["exact"]:
            raise ValueError("同一批样本的增减不一致")
        isolation.append(dict(fresh=key=="isolation",gain=gain,loss=loss,**stats,
                         extra=count(outcomes["E"]["local_probes"],n*30),
                         clean=counts(data["all"]["control"]["E"],clean)))
    weak=[]
    local=source(ARCHIVE,"transfer/local-summary.json")
    if local:
        for key in ("itransformer","dkd","simvp","tdgnn","all"):
            n=64 if key=="all" else 16
            faults=local[key]["fault"]
            stats={m:counts(faults[m],n) for m in "EF"}
            clean={m:counts(local[key]["control"][m],n//2) for m in "EF"}
            triggered=count(faults["F"].get("triggered",0),stats["E"]["inconclusive"])
            moves=count(faults["transitions"].get("inconclusive->failed",0),triggered)
            if (any(t["exact"]+t["wrong"]>t["failed"] for t in stats.values())
                    or stats["F"]["passed"]!=stats["E"]["passed"]
                    or stats["F"]["failed"]-stats["E"]["failed"]!=moves
                    or stats["F"]["exact"]-stats["E"]["exact"]!=moves):
                raise ValueError("局部确认和原诊断之间的变化不一致")
            weak.append(dict(key=key,**stats,clean=clean,triggered=triggered,
                             extra=count(faults["F"].get("extra",0),triggered*30)))
        for field in ("extra","triggered"):
            if sum(r[field] for r in weak[:-1])!=weak[-1][field]:
                raise ValueError("复查次数不匹配")
        for arm in "EF":
            for field in weak[-1][arm]:
                for figures in (weak,[r["clean"] for r in weak]):
                    if sum(r[arm][field] for r in figures[:-1])!=figures[-1][arm][field]:
                        raise ValueError("弱梯度分组计分不完整")
    return dict(trials=trials,balanced=rows,live=live,isolation=isolation,weak=weak,
                alignment=direction_results(ARCHIVE),coverage=coverage_results(ARCHIVE),
                locations=locations(ARCHIVE,live),precision=precision_summary(ARCHIVE),
                positions=coordinates(ARCHIVE),examples=examples(ARCHIVE,live),
                increments=increments_summary(ARCHIVE),sites=site_summary(ARCHIVE),directions=directions(ARCHIVE),
                units=unit_summary(ARCHIVE),shape=shape_summary(ARCHIVE))


def pooling(folder, row, locked):
    """Join only matching, previously published paper IDs. Keep question text private."""
    part = row["split"]
    stem = f"controls-{part}"
    study = source(folder, stem+"-scores.json")
    if study is None:
        return None
    fit = source(folder, stem+".json")
    if (not fit or fit["stage"] != part or study["stage"] != part or
            fit["main"] != sha(folder/("selection.json" if part == "confirm" else "refit.json")) or
            study["fit"] != sha(folder/(stem+".json")) or
            study["controls"] != sha(folder/(stem+".jsonl")) or
            study["main"] != locked["records"] or study["main"] != sha(folder/(part+".jsonl"))):
        raise ValueError("段落聚合比较与已登记的训练或问题集合不一致")
    results = {}
    for key in ("any_of", "sets"):
        source_block = row[key]
        n = source_block["n"]
        block = study[key]
        hits = {k:count(block["hits"][k]["count"],n) for k in "DUSL"}
        if not n or n != block["questions"] or source_block["hits"]["D"] != hits["D"]:
            raise ValueError("注意力比较与主实验的分母或命中数不同")
        comparisons = {}
        for arm in "USL":
            pairs = block["comparisons"]["D-"+arm]
            gain, loss, both, neither = [count(pairs[k],n) for k in ("gained","lost","both","neither")]
            if (gain+both != hits["D"] or loss+both != hits[arm] or
                    gain+loss+both+neither != n or
                    number(pairs["delta_pp"],-100,100) != round(100*(gain-loss)/n,4)):
                raise ValueError("段落排序配对计数与总数不符")
            comparisons[arm] = dict(gain=gain,loss=loss,delta=pairs["delta_pp"],
                                    bounds=interval(pairs["cluster95_pp"]))
        results[key] = dict(hits=hits, comparisons=comparisons)
    return results


def section_results(folder):
    data=source(folder,"sections-scores.json")
    if data is None:
        return None
    if any(data[key] != sha(folder/file) for key,file in (
            ("original","course.json"), ("questions","dev.jsonl"), ("scoring","section_score.py"),
            ("locations","sections-locations.json"), ("frozen","sections-frozen.json"))):
        raise ValueError("分章查找的来源已变化")
    report=data["course"]["counts"]["reference"]
    totals={k:count(report["hits"][k],20) for k in "WGHIJK"}
    rows={paper:{k:count(report["papers"][paper]["hits"][k],5) for k in totals}
          for paper in ("forecast","dkd","simvp","tdgnn")}
    if report["n"]!=20 or any(sum(r[k] for r in rows.values())!=n for k,n in totals.items()):
        raise ValueError("各篇的分章查找记录与合计不符")
    natural=data["dev"]["all"]["any_of"]
    n=count(natural["n"],1005)
    hits={k:count(natural["hits"][k],n) for k in "DHK"}
    if hits["D"]!=source(folder,"dev-scores.json")["any_of"]["hits"]["D"]["count"]:
        raise ValueError("分章检索对照与开发集的主结果不一致")
    return dict(rows=rows,totals=totals,n=n,hits=hits)


def retrieval(root):
    from .supplement_display import reading
    from .bias_display import summary as bias_summary
    from .first_display import results as reading_results
    progress=source(root,"retrieval/progress.json")
    pairs=0
    if progress:
        if progress["split"] not in ("train","dev"):
            raise ValueError("检索语料划分无效")
        dev=progress["split"]=="dev"
        pairs=(137835 if dev else 0)+count(progress["pairs"],46287 if dev else 137835)
    output=[]
    folder=ARCHIVE/"retrieval"
    selection=source(folder,"selection.json")
    choice=None
    if selection:
        x=selection["choice"]
        if x["kind"] not in ("linear","attention") or x["epoch"] not in (1,2,4,8,12,18):
            raise ValueError("段落排序配置无效")
        choice=dict(architecture=x["kind"],epoch=x["epoch"])
    for split in ("confirm","dev"):
        locked=source(folder,split+"-freeze.json")
        if not locked:
            continue
        doc=source(folder,split+"-scores.json")
        if (not choice or not doc or locked["results"]!=sha(folder/(split+"-scores.json"))
                or locked["selection"]!=sha(folder/"selection.json") or
                locked["weights"]!=sha(folder/("final.json" if split=="dev" else "selected.json"))):
            raise ValueError("排序评测与冻结模型不一致")
        row=dict(split=split,papers=count(doc["papers"],281))
        for k in ("any_of","sets"):
            block=doc[k]
            n=count(block["questions"],2593)
            hits={arm:count(block["hits"][arm]["count"],n) for arm in ("A","B","C","D","D12")}
            row[k]=dict(n=n,hits=hits)
        row["pooling"]=pooling(folder,row,locked)
        output.append(row)
    course=source(folder,"course.json")
    coverage=None
    if course and len(output)==2 and course["model"]==sha(folder/"final.json"):
        coverage={k:count(course["coverage"][k],20) for k in "ABCDEFG"}
    done = 184122 if len(output)==2 else (137835 if selection else 0)
    return dict(pairs=max(done,pairs),scores=output,choice=choice,coverage=coverage,
                bias=bias_summary(folder,output) if coverage else None,
                initial=reading_results(folder) if coverage else None,
                focus=reading(folder) if coverage else None,
                sections=section_results(folder) if coverage else None)


def agent(root):
    baseline = source(ARCHIVE,"paths/evaluation.json") or []
    cases = source(root,"paths-v2/evaluation.json") or []
    confirmed = {(t["profile"],t["graph"]):t for t in cases}
    def tally(collection,action):
        return {key:sum(t[action]==key for t in collection) for key in ("pass","repair","hold")}
    rows = []
    for kind in ("cut","forward","control","permutation"):
        def category(e):
            if e["family"] in ("normal","constant","equivalent"):
                return "control"
            return "permutation" if e["key"].startswith("input-swap-") else e["family"]
        items = [e for e in baseline if category(e)==kind]
        updated = [confirmed[(t["profile"],t["graph"])] for t in items if (t["profile"],t["graph"]) in confirmed]
        rows.append(dict(kind=kind,total=len(items),old=tally(items,"old"),first=tally(items,"new"),
                         reviewed=len(updated),second=tally(updated,"new"),
                         repaired=sum(t["new"]=="repair" and t["final"]=="pass" and
                                      bool(t.get("approved")) for t in updated),
                         local=sum(any(x["origin"]=="path_repair" for x in t["repairs"])
                                   and t["final"]=="pass" and bool(t.get("approved")) for t in updated)))
    stress = []
    for v in (1,2):
        source_rows = source(root,f"stress-v{v}/stress.json") or []
        within = [t for t in source_rows if t["category"] in ("single","chain","two")]
        stress.append(dict(total=len(source_rows),within=len(within),
                           passed=sum(r["final"]=="pass" for r in within),
                           preserved=sum(r["final"]=="pass" and r["last_graph"]==r["expected"] for r in within),
                           excess_hold=sum(r["category"]=="over" and r["final"]=="hold" for r in source_rows)))
    return dict(samples=len(baseline),reviewed=len(cases),rows=rows,stress=stress)


def course_results():
    """Only the checked course archive can supply scores, never a local study path."""
    try:
        from ..course.report import published
        report = published()
        if report is None:
            return None

        def fields(record, names):
            return {key: record[key] for key in names}

        levels = ("mixed", "paper", "code")
        result = fields(report, ("budget_seconds", "model"))
        result["overall"] = fields(report["overall"], (*levels, "success_rate", "gap_percent"))
        result["attempts"] = []
        for attempt in report["attempts"]:
            row = fields(attempt, ("id", "profile", "gap_percent", "reference"))
            for key in ("system_usage", "judge_usage"):
                usage = attempt.get(key)
                row[key] = fields(usage, ("calls", "failed", "input_tokens", "output_tokens",
                                         "usage_unknown")) if usage else None
            row["execution"] = fields(attempt["execution"],
                                      ("success", "metric", "value", "scope", "elapsed_seconds", "reasons"))
            row["scores"] = fields(attempt["scores"], levels)
            row["reviews"] = {
                level: [fields(item, ("label", "points", "reason", "candidate", "reference"))
                        for item in attempt["reviews"].get(level, [])]
                for level in levels
            }
            result["attempts"].append(row)
        return result
    except ModuleNotFoundError as exc:
        if exc.name in ("paperflow.course", "paperflow.course.report"):
            return None
        return {"unavailable": True}
    except (ImportError, ValueError, TypeError, KeyError, AttributeError, OSError, RuntimeError, AssertionError):
        # A broken optional archive must not block the other views or expose paths.
        return {"unavailable": True}


def overview(path=None):
    root = ARCHIVE if path is None else Path(path).resolve()
    if not root.is_dir():
        raise ValueError("找不到实验记录目录")
    try:
        return dict(mode="archive" if path is None else "local",transfer=transfers(),retrieval=retrieval(root),
                    agent=agent(root),traffic=traffic(root),dkd=dkd(root),course=course_results())
    except (KeyError,TypeError,IndexError,AttributeError,OSError) as exc:
        raise ValueError("实验摘要不完整，请检查本地实验记录") from exc
