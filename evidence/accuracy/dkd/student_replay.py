"""Compare one-path EMA delivery with the matching frozen arm, without counting a new trial."""
import argparse
from pathlib import Path

from .. import weight_replay
from ..pairs import need
from . import budget,score
from .score import HERE,CODE,read,sha


def audit(root,end,*,official=False,bind=False):
    need(end in (20,24,48),"Unknown endpoint")
    src = root/({20:"at-20",24:"budget/linear",48:"horizon/linear"}[end])
    if end==20:
        score.audit(root,end,official)
    else:
        budget.scores(root,official=official,end=end)
    dest = root/f"student-{end}-ema"
    plan,prior = (read(p/"plan.json") for p in (dest,src/"test"))
    main,other = [p["arms"]["C"] for p in (plan,prior)]
    branch = {20:[],24:[[24,"linear"]],48:[[24,"flat"],[44,"plateau"],[48,"linear"]]}
    need(plan["test_used_for_selection"] is False and plan["epoch"]==prior["epoch"]==end
         and plan["freeze"]==sha(src/"freeze.json")==prior["freeze"] and plan["branches"]==branch[end]
         and plan["batch_size"]==64 and plan["calibration_size"]==8192 and plan["ids_sha256"]==prior["ids_sha256"]
         and plan["training"]==prior.get("training",prior.get("training_sha256"))
         and plan["test"]==prior.get("test",prior.get("test_sha256"))
         and plan["code"]==sha(CODE/"dkd_student.py") and plan["calibration"]==sha(CODE/"dkd_eval.py")
         and plan["views"]==sha(CODE/"dkd_flip.py") and list(plan["arms"])==["C"]
         and main["calibrated"] is True and main["source"]=="ema" and main["snapshot"]==other["snapshot"],
         "Changed model, calibration or training path")
    keys = other["weight"],main["weight"]
    if bind:
        weight_replay.bind(dest/"weights.json",src/"test/C.pt",dest/"C.pt",*keys,62)
    weight_replay.validate(read(dest/"weights.json"),*keys,62)
    claim = read(dest/"verified.json")
    need(claim["status"]=="verified" and claim["epoch"]==end and claim["arm"]=="C"
         and claim["plan"]==sha(dest/"plan.json"),"Wrong delivery")
    for name,prefix,path in (("original","test",dest),("two_views","flip",dest/"flip")):
        expected = read(src/prefix/"verified.json")["scores"]["C"]
        need(claim[name]==expected and sha(path/"C-classes.npy")==expected["classes_sha256"]
             ==sha(src/prefix/"C-classes.npy") and expected["count"]==10000
             and expected["hits"]/100==expected["top1"],"Replayed scores or classifications differ")
    return dict(epoch=end,identical_file=keys[0]==keys[1],tensors=62,raw=claim["original"]["top1"],
                two_views=claim["two_views"]["top1"],same_predictions=True)


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--epoch",type=int,choices=(20,24,48),action="append")
    p.add_argument("--root",type=Path,default=HERE)
    p.add_argument("--official",action="store_true")
    p.add_argument("--bind",action="store_true",help="Write or check a local receipt for every parameter")
    args = p.parse_args()
    for n in args.epoch or [20,24,48]:
        print(audit(args.root,n,official=args.official,bind=args.bind))
