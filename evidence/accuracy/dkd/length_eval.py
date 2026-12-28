"""Lock both 60-epoch students and their train-only adjustments before evaluation."""
import argparse
import hashlib
from pathlib import Path

import torch

from run_experiment import exclusive_run
from paperflow.catalog import read, sha
from paperflow.quality import budget_run as prior, common, classifier_fit as fit, classifier_update as step
from paperflow.quality import dkd_student as single, dkd_eval as ev, dkd_flip as io, student_adjust as adjust
from paperflow.store import Job
from paperflow.training import check
from . import length_run as train, length_audit as rules, length_score as score


def recover(job, root, arm):
    module, cfg, teacher, student, opt, avg, path = train.restore_parent(job, root)
    source = root/"length"/arm
    final = rules.verify(root, arm)
    signature = rules.signature(root, arm)
    progress = prior.restore(source, signature, student, opt, avg, 48)
    ev.cpu.frozen(teacher, signature["teacher"])
    check(all(final[k] == value for k, value in progress.items())
          and sha(source/"raw.pt") == final["raw"]
          and prior.snapshot(student) == final["raw_snapshot"]
          and prior.snapshot(avg.model) == final["ema_snapshot"]
          and prior.momentum(opt) == final["momentum"]
          and opt.param_groups[0]["lr"] == train.rate(arm, rules.TOTAL-1)
          and hashlib.sha256(torch.get_rng_state().numpy().tobytes()).hexdigest() == final["rng"],
          "Cannot recover the declared final state")
    return module, cfg, path, final


def prepare(job, root, arm, strict):
    src = root/"length"/arm
    dest = src/"evaluation"
    module, cfg, path, final = recover(job, root, arm)
    net = ev.student(module, src/"raw.pt", final["raw_snapshot"], final["raw"])
    images, labels = ev.cpu.split_data(path, True)
    a, b = step.separate(labels)
    pins = dict(split=sha(path), setup=sha(root/"study.json"), fitting=step.digest(a), selection=step.digest(b))
    strict = strict or (dest/"plan.json").exists()
    if strict:
        check((dest/"plan.json").is_file() and all((dest/"student"/x).is_file()
              for x in ("features.npy", "scores.npy", "fingerprints.json")), "Missing train-only evidence")
    sample = fit.cached(dest/"student", net, images, cfg, features=True, pins=pins)
    head, trials = adjust.choose(sample, labels, fit.matrix(net), a, b)
    changed = ev.student(module, src/"raw.pt", final["raw_snapshot"], final["raw"])
    fit.apply_head(changed, head)
    updated = adjust.only_head(net, changed, bool(trials["selected"]["size"]))
    models = {"A": net, "L": changed}
    proposal = dict(arm=arm, epoch=60, source=sha(src/"freeze.json"), code=score.dependencies(),
                    teacher_unchanged=True, test_used_for_selection=False, test=ev.cpu.TEST_SHA,
                    features=sha(dest/"student/fingerprints.json"), updated=updated, adjustment=trials,
                    models={k: ev.snapshot(m) for k, m in models.items()})
    # Write the parent last. An interruption between weight writes can be resumed.
    for key, model in models.items():
        folder = dest/key
        folder.mkdir(exist_ok=True)
        path = folder/(key+".pt")
        if not path.is_file():
            check(not strict and not (folder/"plan.json").exists(), "Missing locked weight file")
            common.weights(path, model.state_dict())
        meta = dict(snapshot=proposal["models"][key], weight=sha(path))
        ev.student(module, path, meta["snapshot"], meta["weight"])
    io.freeze(dest/"plan.json", proposal)
    for key in models:
        folder = dest/key
        meta = dict(snapshot=proposal["models"][key], weight=sha(folder/(key+".pt")))
        if (root/"length/lock.json").exists():
            check((folder/"plan.json").is_file(), "Missing locked decision")
        io.freeze(folder/"plan.json", dict(parent=sha(dest/"plan.json"), epoch=60, arms={key: meta}))
    print("fixed", arm, trials["selected"]["size"], flush=True)
    return module, cfg


def evaluate(job, root, arm, verify):
    module, cfg = prepare(job, root, arm, True)
    path = ev.training_inputs(job.profile.card).resources["test_data"]
    check(sha(path) == ev.cpu.TEST_SHA, "Test data changed")
    for k in score.MODELS:
        dest = root/"length"/arm/"evaluation"/k
        if verify or (dest/"verified.json").is_file():
            check(all((dest/x).is_file() for x in ("verified.json", k+"-logits.npy", k+"-classes.npy",
                  "flip/"+k+"-flipped.npy", "flip/"+k+"-classes.npy")), "Incomplete replay inputs")
        (dest/"flip").mkdir(exist_ok=True)
        result = single.predict(module, cfg, path, dest, k, read(dest/"plan.json"))
        io.freeze(dest/"verified.json", result)
        print(arm, k, result["original"]["top1"], result["two_views"]["top1"], flush=True)


def execute(base, out, action):
    root = single.destination(base, out)
    torch.set_num_threads(4)
    torch.use_deterministic_algorithms(True)
    with exclusive_run(base), exclusive_run(root/"length"):
        job = Job(base)
        ticket = root/"length/lock.json"
        if action == "fit":
            rules.training(root)
            for arm in rules.DECAY:
                with exclusive_run(root/"length"/arm):
                    prepare(job, root, arm, ticket.exists())
            io.freeze(ticket, score.lock(root))
            return
        check(read(ticket) == score.lock(root), "Both students and step sizes must be frozen")
        for arm in rules.DECAY:
            with exclusive_run(root/"length"/arm):
                evaluate(job, root, arm, action == "verify")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--base", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--action", required=True, choices=("fit", "score", "verify"))
    a = p.parse_args()
    execute(a.base, a.out, a.action)
