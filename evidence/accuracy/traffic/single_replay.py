"""Check the repaired-parent replay against the matching single development trajectory."""
import argparse
from dataclasses import replace
from pathlib import Path

import numpy as np

from paperflow.catalog import ROOT, read, sha
from ..pairs import need
from ..provenance import lineage
from .. import weight_replay
from .score import HERE, CODE, choice, validate, run_seed, check_curve, close

OUT = HERE.parent/"traffic-one"
PARENT = HERE.parent/"paths-v2/traffic"
FOLDER = "s2026-d256-late"


def admission(out):
    record, proof = read(out/"single.json"), read(out/"admission.json")
    permit = read(PARENT/"permit.json")
    old = lineage("itransformer")
    need(permit["revision"] == 1 and len(permit["chain"]) == 2 and
         permit["inputs_sha256"] == sha(ROOT/"evidence/p0_live/itransformer/inputs.json") and
         permit["model_sha256"] == old.model and sha(PARENT/"permit.json") != old.permit,
         "Need the independently repaired parent with the same final source")
    for i, link in enumerate(permit["chain"]):
        need(link == dict(source=sha(PARENT/f"r{i}.source.json"),checks=sha(PARENT/f"r{i}.checks.json")),
             "Repair provenance differs")
    winner = choice(HERE, old)
    study = read(HERE/FOLDER/"study.json")
    need((record["width"],record["flat"],record["mode"]) ==
         (winner["width"],winner["flat"],winner["mode"]) == (256,6,"ema") and
         record["config"] == study["config"] and record["decay"] == study["decay"] and
         record["seed"] == 2026 and record["model"] == old.model and
         record["parent"] == "traffic-reconnect" and record["test_used_for_selection"] is False and
         record["original_permit"] == proof["parent"] == sha(PARENT/"permit.json") and
         record["selection"] == sha(HERE/"selection.json") and
         proof["setup"] == sha(out/"single.json") and proof["evidence"] == study["gate"] and
         proof["evidence"]["digest"] == sha(out/"gate-256.json"), "Different admission")
    for key, file in dict(trainer="traffic_run",scorer="traffic_eval",runner="traffic_single",
                          width_check="width_gate",averaging="common").items():
        need(record[key] == sha(CODE/(file+".py")), "Study code drift")
    return replace(old,permit=proof["parent"])


def without_time(history):
    return [{k:v for k,v in row.items() if k!="seconds"} for row in history]


def audit(out, reference=None):
    parent = admission(out)
    checkpoint, rows = validate(out, 2026, 256, 6, parent)
    old_checkpoint, old_rows = validate(HERE, 2026, 256, 6)
    old_plan, old_scores, old_errors, _ = run_seed(HERE,2026,choice(HERE))
    d = out/"test"
    plan = read(d/"plan.json")
    study = read(out/FOLDER/"study.json")
    need(study["base_run"] == "traffic-reconnect" and study["gate"] == read(out/"admission.json")["evidence"]
         and plan["admission"] == sha(out/"admission.json") and plan["arms"] == {"selected":checkpoint["ema"]}
         and all(plan[x] == old_plan[x] for x in ("model","shape","data_sha256","card_sha256","seed","test_used_for_selection")),
         "Invalid frozen replay model")
    rec, pred = read(d/"verified.json"), read(d/"selected.json")
    trial = rec["score"]
    need(rec["audit"] == old_scores["audit"] and rec["status"] == "verified"
         and rec["metric"] == old_scores["metric"] and pred["checkpoint"] == checkpoint["ema"]["checkpoint"]
         and rec["plan"] == pred["plan"] == sha(d/"plan.json")
         and all(trial[k]==v for k,v in pred.items())
         and trial["forecast_windows"] == trial["windows"] == 3413
         and trial["elements"] == 3413*96*862 and close(trial["sse"]/trial["elements"],trial["mse"])
         and trial["discrepancy"] == abs(trial["mse"]-trial["recalculated_mse"]) < 1.e-11,
         "Recount does not match raw prediction record")
    repeated = check_curve(d,"selected",trial)
    old_hash, new_hash = old_checkpoint["ema"]["checkpoint"], checkpoint["ema"]["checkpoint"]
    proof = out/"weights.json"
    if reference is not None:
        file = "ema-%02d.pt"%checkpoint["ema"]["epoch"]
        weight_replay.bind(proof,reference/FOLDER/file,out/FOLDER/file,old_hash,new_hash,28)
    weight_replay.validate(read(proof),old_hash,new_hash,28)
    return dict(history_equal=without_time(old_rows) == without_time(rows),
                container_bytes_equal=old_hash==new_hash,weights_equal=True,
                forecasts_equal=trial["predictions_sha256"] == old_scores["scores"]["selected"]["predictions_sha256"],
                maximum_window_gap=float(np.max(np.abs(repeated-old_errors["selected"]))),
                mse=trial["recalculated_mse"])


if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=OUT)
    parser.add_argument("--admission-only", action="store_true")
    parser.add_argument("--reference",type=Path,help="Compare both local state files and write a hash receipt")
    args=parser.parse_args()
    if args.admission_only:
        print("validated parent permit",admission(args.root).permit)
    else:
        result=audit(args.root,args.reference)
        print(result)
        need(all(result[k] for k in ("history_equal","weights_equal","forecasts_equal")) and
             result["maximum_window_gap"] == 0., "Same-seed replay was not exact")
