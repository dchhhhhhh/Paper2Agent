"""Link a repaired run to the development fit, original test scores and the new full prediction."""
import argparse
from pathlib import Path

import numpy as np

from paperflow.catalog import read,sha
from ..pairs import need
from . import single_replay
from .readout import check_fit
from .score import HERE,CODE,check_curve,compare,close


def fit_replay(root):
    previous = single_replay.audit(root)
    need(previous["history_equal"] and previous["weights_equal"] and previous["forecasts_equal"]
         and previous["maximum_window_gap"]==0., "Baseline replay was not exact")
    ref = HERE/"readout/2026"
    old = check_fit(HERE,2026)
    base = read(ref/"inputs.json")
    target = root/"refinement"
    doc,fit = read(target/"inputs.json"),read(target/"fit.json")
    need(doc["admission"]==sha(root/"admission.json") and doc["seed"]==2026
         and doc["selection"]==sha(ref/"fit.json") and doc["regularization"]==.01
         and doc["test_used_for_selection"] is False and doc["fit_split"]=="train"
         and doc["original"]==read(root/"test/plan.json")["arms"]["selected"]
         and all(doc[k]==base[k] for k in ("policy","equations","fitter","origins"))
         and doc["runner"]==sha(CODE/"traffic_refine.py") and doc["evaluation"]==sha(CODE/"readout_eval.py")
         and fit["inputs"]==sha(target/"inputs.json"), "Changed fit selection or incorrect parent")
    for k,name in (("training","train.json"),("validation","validation.json")):
        moments = read(target/name)
        need(fit[k]==sha(target/name) and moments["inputs"]==fit["inputs"] and
             moments==dict(read(ref/name),inputs=fit["inputs"]), "Different sample moments")
    need(old["selected"]["strength"]==doc["regularization"] and fit["trials"]==[old["selected"]]
         and all(fit[k]==old[k] for k in ("selected","base","head","baseline"))
         and len(bytes.fromhex(fit["weight"]))==32, "Different output layer")
    return fit


def audit(root):
    fit_replay(root)
    ref,d = HERE/"readout/2026",root/"refinement"
    old,report = read(ref/"verified.json"),read(d/"verified.json")
    raw,score = read(d/"predictions.json"),report["score"]
    orig = read(root/"test/verified.json")
    need(report["status"]==old["status"]=="verified" and report["audit"]==old["audit"]==orig["audit"]
         and report["audit"]["truth_elementwise_exact"] is True and report["original"]==sha(root/"test/verified.json")
         and report["predictions"]==sha(d/"predictions.json")==old["predictions"]==sha(ref/"predictions.json")
         and report["fit"]==sha(d/"fit.json") and raw["baseline_equal"] is True
         and all(score[k]==v for k,v in raw.items()) and score["elements"]==3413*862*96
         and close(score["sse"]/score["elements"],score["mse"])
         and abs(score["mse"]-score["recalculated_mse"])==score["discrepancy"]<1.e-11
         and all(score[k]==old[k] for k in ("recalculated_mse","discrepancy","lead_mse","per_24h",
                                            "by_window_sha256","forecast_windows")), "Recount changed")
    before = check_curve(root/"test","selected",orig["score"])
    after = check_curve(d,"refit",score)
    need(np.array_equal(after,check_curve(ref,"refit",dict(mse=raw["mse"],**old))),
         "Changed error on at least one window")
    stats = compare(before,after,report["pairs"])
    return dict(baseline=orig["score"]["recalculated_mse"],refit=score["recalculated_mse"],
                origins=stats["origins"],history_and_prediction_hashes_equal=True)


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root",type=Path,default=single_replay.OUT)
    p.add_argument("--fit-only",action="store_true")
    args = p.parse_args()
    if args.fit_only:
        print(fit_replay(args.root)["selected"])
    else:
        print(audit(args.root))
