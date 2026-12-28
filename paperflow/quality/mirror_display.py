"""Verify the lightweight four-way table before projecting any numbers into the UI."""
from .comparison_display import ARCHIVE, compare, count, digest, interval, number, require, source

NAMES = ("24","24-1","24-2","48")
ORDER = ("L","L2","M","M2")
PAIRS = {"training":(0,2), "training_two":(1,3), "inference_L":(0,1),
         "inference_M":(2,3), "one_vs_two":(1,2)}


def results(folder, key, signature, epoch):
    verified=source(folder,"verified.json")
    require(signature==digest(folder,"verified.json") and verified["plan"]==digest(folder,"plan.json")
            and verified["arm"]==key and verified["epoch"]==epoch and verified["status"]=="verified"
            and verified["two_views"]["original"]==verified["original"]["hits"])
    for name,prefix in (("original",""),("two_views","flip/")):
        view=verified[name]
        require(view["classes_sha256"]==digest(folder,prefix+key+"-classes.npy",11000)
                and view["count"]==view["replay_rows"]==10000 and number(view["max_abs_error"])<1e-5
                and count(view["hits"],10000)/100==view["top1"])
        yield view["hits"],verified["two_views"]["correct_by_class"][name]


def effects(item, readings):
    table=item["data"]
    require(len(table)==100 and all(len(row)==16 and sum(count(v,100) for v in row)==100 for row in table))
    hits=[]
    for j,k in enumerate(ORDER):
        total,counts=readings[j]
        require(total/100==item["top1"][k] and sum(count(x,100) for x in counts)==total
                and counts==[sum(v for q,v in enumerate(row) if q&(1<<j)) for row in table])
        hits.append(total)
    changes={}
    for tag,(i,j) in PAIRS.items():
        obs=item["effects"][tag]
        pairs=[]
        for row in table:
            sub=[0]*4
            for q,v in enumerate(row):
                sub[int(not q&(1<<i)) + 2*int(not q&(1<<j))]+=v
            pairs.append(sub)
        changes[tag]=compare(dict(obs,data=pairs),hits[i],hits[j],obs["pairs"])
    hist=[0]*5
    for q,values in enumerate(zip(*table,strict=True)):
        a,b,c,d=((q>>k)&1 for k in range(4))
        hist[2+a-b-c+d]+=sum(values)
    delta=(hits[0]-hits[1]-hits[2]+hits[3])/100
    pair=item["interaction"]
    require(pair["counts"]==hist and pair["delta_pp"]==delta)
    return dict(top1=[x/100 for x in hits],changes=changes,delta=delta,bounds=interval(pair["interval_pp"]))


def projection(root):
    study=root/"dkd"
    base=study/"mirror"
    require(base.resolve().is_relative_to(root.resolve()))
    report=source(base,"paired.json")
    if report is None:
        return []
    lock=source(base,"lock.json")
    require(report["lock"]==digest(base,"lock.json") and report["order"]==list(ORDER)
            and report["primary"]=="48/training" and set(lock)==set(report["cases"])==set(NAMES)
            and len({d["reflection"] for d in lock.values()})==1)
    output=[]
    for k in NAMES:
        alt="-" in k
        n=int(k[:2])
        work=study/("shuffle/"+k[-1]+"/evaluation" if alt else "student-"+k+"-adjusted")
        old=work/"label" if alt else work
        folder=base/k
        for path in (work,old,folder):
            require(path.resolve().is_relative_to(root.resolve()))
        spec=source(folder,"plan.json")
        trial=spec["adjustment"]
        grid=trial["trials"]
        step=number(trial["selected"]["size"],0,2)
        parent=source(work,"plan.json")["adjustment"]
        cache=source(folder,"fit/fingerprints.json")["inputs"]
        require(lock[k]["plan"]==digest(folder,"plan.json") and spec["epoch"]==n
                and spec["condition"]==k and spec["test_used_for_selection"] is False
                and spec["policy"]==digest(ARCHIVE,"dkd/MIRROR.md")
                and spec["parent"]==digest(work,"plan.json")
                and spec["original"]==digest(work,"student/fingerprints.json")
                and spec["reflected"]==digest(folder,"fit/fingerprints.json")
                and spec["programs"]["mirror_score.py"]==digest(ARCHIVE,"dkd/mirror_score.py")
                and spec["programs"]["mirror_run.py"]==digest(ARCHIVE,"dkd/mirror_run.py")
                and cache["split"]=="train" and cache["images"]==40000
                and cache["pins"]["width_flip"]==lock[k]["reflection"]
                and cache["model"]["buffers"]==spec["arms"]["M"]["snapshot"]["buffers"]
                and lock[k]["step"]==step and trial["fit_rows"]==80000
                and grid[0]==parent["trials"][0] and trial["original"]==parent["original"]
                and [r["size"] for r in grid]==[0.,.0625,.125,.25,.5,1.,2.]
                and all(r["n"]==10000 and count(r["correct"],10000)>=0 for r in grid)
                and trial["selected"]==max(grid,key=lambda r:r["correct"]))
        item=report["cases"][k]
        readings=[*results(old,"label" if alt else "L",item["compare"],n),
                  *results(folder,"M",item["student"],n)]
        output.append(dict(condition=k,step=step,**effects(item,readings)))
    return output
