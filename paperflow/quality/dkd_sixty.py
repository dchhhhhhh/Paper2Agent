"""Deliver one DKD student at epoch 60. No other schedule or intermediate test is required."""
from __future__ import annotations

import argparse
from pathlib import Path

import torch

from evidence.accuracy.dkd import length_audit, length_eval as ev, length_run as final
from run_experiment import exclusive_run
from ..catalog import read, sha
from ..store import Job
from ..training import check
from . import budget_run as schedule, dkd_flip as io, dkd_student as one

PREFIX = ((24, "flat"), (44, "plateau"), (48, "flat"))


def prefix(job, root, verify):
    one.continue_path(job, root, 20, verify)
    for end, name in PREFIX:
        dest = one.folder(root, end, name)
        if not (dest/"freeze.json").is_file():
            check(not verify, "缺少恒定学习率的完整训练断点")
            schedule.train(job, root, name, end=end, resume=(dest/"study.json").is_file())


def ticket(root, arm):
    src = root/"length"/arm
    output = src/"evaluation"
    fit = read(output/"plan.json")
    check(fit["source"] == sha(src/"freeze.json") and fit["arm"] == arm and fit["epoch"] == 60
          and fit["test_used_for_selection"] is False, "训练与分类层记录不匹配")
    return dict(arm=arm, epoch=60, prefix=[sha(one.folder(root, e, k)/"freeze.json") for e, k in PREFIX],
                source=fit["source"], fit=sha(output/"plan.json"), step=fit["adjustment"]["selected"]["size"],
                plans={k: sha(output/k/"plan.json") for k in ("A", "L")}, test=fit["test"])


def guard(root, arm, verify):
    folder = root/"length"
    other, = set(length_audit.DECAY)-{arm}
    check(not (folder/other/"study.json").exists() and not (folder/"lock.json").exists()
          and not (folder/"paired.json").exists(), "这里已有双组对照，请用 length_eval 复核，或指定单独的输出目录")
    src = folder/arm
    selected = src/"delivery.json"
    tested = any((src/"evaluation"/k/"verified.json").exists() for k in ("A", "L"))
    if verify or tested:
        check(selected.is_file(), "需要先固定单组学生")
    if selected.exists():
        check(read(selected) == ticket(root, arm), "交付前的方案已改变")
    return selected


def run(base, out, arm, action):
    check(arm in length_audit.DECAY and action in ("deliver", "fit", "verify"), "Unknown path")
    root = one.destination(base, out)
    verify = action == "verify"
    torch.set_num_threads(4)
    torch.use_deterministic_algorithms(True)
    with exclusive_run(base):
        selected = guard(root, arm, verify)
        job = Job(base)
        locked = selected.exists()
        prefix(job, root, verify or locked)
        src = root/"length"/arm
        with exclusive_run(root/"length"):
            if not (src/"freeze.json").is_file():
                check(not verify and not locked, "缺少末轮训练结果")
                final.train(base, root, arm)
            with exclusive_run(src):
                guard(root, arm, verify)
                if not locked or action == "fit":
                    ev.prepare(job, root, arm, locked)
                    io.freeze(selected, ticket(root, arm))
                print("第 60 轮 · 末段", length_audit.DECAY[arm], "轮 · 分类层步幅",
                      read(selected)["step"], flush=True)
                if action != "fit":
                    ev.evaluate(job, root, arm, verify)
                    check(read(selected) == ticket(root, arm), "已固定的学生发生改变")
                    for key in ("A", "L"):
                        print(key, src/"evaluation"/key/(key+".pt"))
    return selected


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--arm", required=True, choices=tuple(length_audit.DECAY))
    parser.add_argument("--action", choices=("deliver", "fit", "verify"), default="deliver")
    args = parser.parse_args()
    run(args.base, args.out, args.arm, args.action)
