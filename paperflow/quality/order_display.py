"""Read-only projection for the two repetitions with shared training through epoch 20."""
from .comparison_display import ARCHIVE, compare, digest, require, source, count, number

ROOT = ARCHIVE.parents[1]

ARMS=("flat","linear","label")
VIEWS=(("original",""),("two_views","flip/"))


def _check_training(d,reg,case):
    study=source(d,"study.json")
    reference=dict(reg)
    require(reference.pop("arm")=="flat" and reg["total_updates"]==3128
            and reg["test_used_for_selection"] is False)
    expected=dict(reference, case=case, seed=20261218+case, from_epoch=20, to_epoch=24,
                  protocol=digest(ARCHIVE,"dkd/SHUFFLE.md"), program=digest(ARCHIVE,"dkd/reshuffle.py"),
                  sampling=digest(ROOT,"dkd_cpu.py"))
    require(study==expected)
    runs=[]
    for arm in ARMS[:2]:
        header=source(d,arm+"/study.json")
        final=source(d,arm+"/freeze.json")
        progress=source(d,arm+"/progress.json")
        require(header==dict(study,arm=arm) and final["study"]==digest(d,arm+"/study.json")
                and final["teacher_unchanged"] is True and final["epoch"]==24 and final["updates"]==3128
                and progress["updates"]==3128 and progress["epoch"]==24 and progress["samples"]==50000
                and final["checkpoint"]==progress["sha256"] and len(final["epochs"])==4)
        schedule=source(d.parents[1],"budget/"+arm+"/freeze.json")
        for row,ref in zip(final["epochs"],schedule["epochs"],strict=True):
            require(all(row[k]==ref[k] for k in ("updates","batches","lr_first","lr_last","lr_digest")))
        runs.append(final)
    a,b=runs
    require(a["rng"]==b["rng"] and a["first"]==b["first"] and a["raw_snapshot"]!=b["raw_snapshot"])
    for e,(x,y) in enumerate(zip(a["epochs"],b["epochs"],strict=True),21):
        require(x["epoch"]==y["epoch"]==e and x["samples"]==y["samples"]==50000
                and x["order"]==y["order"] and x["inputs"]==y["inputs"])
    return runs


def _students(d,case,record,step,runs):
    folder=d/"evaluation"
    require(folder.resolve().is_relative_to(d.resolve()))
    study=source(folder,"plan.json")
    trial=study["adjustment"]
    grid=trial["trials"]
    require(study["case"]==case and study["epoch"]==24 and study["test_used_for_selection"] is False
            and study["inputs"]==[digest(d,arm+"/freeze.json") for arm in ARMS[:2]]
            and study["study"]==digest(d,"study.json") and study["teacher_unchanged"] is True
            and study["program"]==digest(ARCHIVE,"dkd/reshuffle_evaluate.py")
            and study["policy"]==digest(ARCHIVE,"dkd/SHUFFLE.md")
            and study["features"]==digest(folder,"student/fingerprints.json")
            and study["classifier"]==digest(ROOT,"paperflow/quality/student_adjust.py")
            and study["algorithm"]==digest(ROOT,"paperflow/quality/classifier_update.py")
            and study["predict"]==digest(ROOT,"paperflow/quality/dkd_student.py")
            and study["flip"]==digest(ROOT,"paperflow/quality/dkd_flip.py")
            and study["test"]==source(d.parents[1],"student-24-raw/plan.json")["test"]
            and trial["fit_rows"]==40000 and [r["size"] for r in grid]==[0.,.0625,.125,.25,.5,1.,2.]
            and all(r["n"]==10000 and count(r["correct"],10000)>=0 for r in grid)
            and trial["selected"]==max(grid,key=lambda r:r["correct"])
            and number(trial["selected"]["size"],0,2)==step==record["step"]
            and record["files"]==[digest(folder,k+"/verified.json") for k in ARMS])
    scores=[]
    for i,k in enumerate(ARMS):
        plan=source(folder,k+"/plan.json")
        snap=plan["arms"][k]["snapshot"]
        result=source(folder,k+"/verified.json")
        require(plan["parent"]==digest(folder,"plan.json") and plan["epoch"]==24 and result["epoch"]==24
                and snap==study["models"][k] and result["arm"]==k and result["status"]=="verified"
                and result["plan"]==digest(folder,k+"/plan.json")
                and result["two_views"]["original"]==result["original"]["hits"])
        if i<2:
            require(snap==runs[i]["raw_snapshot"])
        else:
            require(snap["buffers"]==runs[1]["raw_snapshot"]["buffers"]
                    and (snap!=runs[1]["raw_snapshot"])==bool(step))
        for v,prefix in VIEWS:
            row=result[v]
            require(row["classes_sha256"]==digest(folder,k+"/"+prefix+k+"-classes.npy",11000)
                    and number(row["max_abs_error"])<1e-5
                    and row["count"]==row["replay_rows"]==10000 and count(row["hits"],10000)/100==row["top1"])
        scores.append(result)
    if not step:
        require(all(scores[1][v]==scores[2][v] for v,_ in VIEWS))
    return scores


def _view(scores,view,raw):
    hits=[s[view]["hits"] for s in scores]
    require(raw["top1"]==[x/100 for x in hits])
    entry=dict(top1=raw["top1"])
    for j,change in enumerate(("schedule","adjustment")):
        cells=raw[change]
        entry[change]=compare(cells,hits[j],hits[j+1],cells["pairs"])
        for pos,ix in ((j,2),(j+1,1)):
            require(scores[pos]["two_views"]["correct_by_class"][view]==[t[0]+t[ix] for t in cells["data"]])
    return entry


def order_effect(root):
    base=root/"dkd/shuffle"
    require(base.resolve().is_relative_to(root.resolve()))
    result=source(base,"paired.json")
    if result is None:
        return []
    lock=source(base,"lock.json")
    require(result["lock"]==digest(base,"lock.json") and lock["epoch"]==24
            and result["analysis"]==lock["analysis"]==digest(ARCHIVE,"dkd/reshuffle_score.py")
            and lock["policy"]==digest(ARCHIVE,"dkd/SHUFFLE.md") and len(lock["sizes"])==2
            and result["paired"]==digest(ARCHIVE,"pairs.py") and set(result["cases"])=={"1","2"}
            and lock["plans"]==[digest(base,f"{case}/evaluation/{k}/plan.json") for case in (1,2) for k in ARMS])
    original=source(root,"dkd/budget/flat/study.json")
    require(original["warmup"]==digest(root,"dkd/at-20/freeze.json")
            and original["start_student"]==source(root,"dkd/at-20/freeze.json")["raw_snapshot"]
            and original["teacher"]==source(root,"dkd/finished.json")["teacher"])
    epochs=[source(root,"dkd/budget/flat/freeze.json")["epochs"]]
    rows=[]
    for case in (1,2):
        d=base/str(case)
        require(d.resolve().is_relative_to(base.resolve()))
        runs=_check_training(d,original,case)
        epochs.append(runs[0]["epochs"])
        record=result["cases"][str(case)]
        step=lock["sizes"][case-1]
        scores=_students(d,case,record,step,runs)
        rows.append(dict(case=case,step=step,views={v:_view(scores,v,record["views"][v]) for v,_ in VIEWS}))
    for entries in zip(*epochs,strict=True):
        require(all(len({e[k] for e in entries})==3 for k in ("order","inputs")))
    return rows
