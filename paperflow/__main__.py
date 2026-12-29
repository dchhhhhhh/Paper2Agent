"""Local entry points for Paper2Agent."""
import argparse
from pathlib import Path

from run_experiment import exclusive_run

from .catalog import RUNS, PROFILES
from .reading import analyze, input_check
from .store import Job, valid_id


def prepare(path):
    with exclusive_run(path):
        job = Job(path)
        if job.has("spec.json"):
            print("已保存规格", job.file("spec.json"))
            return
        try:
            if input_check(job):
                analyze(job)
        except Exception as exc:
            job.event(job.state["stage"], "interrupted", f"{type(exc).__name__} · 已保留可恢复的阶段记录")
            raise
        print(job.state["id"], job.state["status"], job.state["events"][-1]["message"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=RUNS)
    commands = parser.add_subparsers(dest="action", required=True)
    create = commands.add_parser("new")
    create.add_argument("profile", choices=list(PROFILES))
    create.add_argument("--mode", choices=["reviewed", "live"], default="reviewed")
    create.add_argument("--fault", action="store_true")
    create.add_argument("--name")
    create.add_argument("--paper", type=Path)
    commands.add_parser("prepare").add_argument("task")
    commands.add_parser("generate").add_argument("task")
    advance = commands.add_parser("run")
    advance.add_argument("task")
    advance.add_argument("--train", action="store_true")
    advance.add_argument("--first-check", action="store_true")
    fork = commands.add_parser("challenge")
    fork.add_argument("task")
    fork.add_argument("--name")
    fork.add_argument("--variant", choices=("standard","gradient"), default="standard")
    commands.add_parser("status").add_argument("task")
    commands.add_parser("audit").add_argument("task")
    diagnostic = commands.add_parser("diagnose", help="对每个实现版本只读复查梯度，不更改准入")
    diagnostic.add_argument("task")
    diagnostic.add_argument("--isolate", action="store_true", help="用新方向逐一确认可疑张量，并检查其余张量")
    diagnostic.add_argument("--supplement", action="store_true", help="包含逐一复查，并对有线索的待核项补测弱梯度")
    diagnostic.add_argument("--sweep", action="store_true", help="增加引导方向，未定位时逐张量复查，包括整组已通过的实现")
    diagnostic.add_argument("--zeros", action="store_true", help="包括逐张量复查，再独立测量报告为零的梯度坐标")
    diagnostic.add_argument("--retrace", action="store_true", help="包括零坐标复查，另用前向重放提出位置，回到原程序测量")
    diagnostic.add_argument("--coordinates", action="store_true", help="包含前向重放，复查同一张量多个位置，超限时只列已确认示例")
    diagnostic.add_argument("--increments", action="store_true", help="包含坐标复核，对两次匹配且仍待核的微弱斜率分项计算变化")
    diagnostic.add_argument("--sites", action="store_true", help="独立从源代码行定位可能的梯度截断，仅在内存中验证")
    diagnostic.add_argument("--directions", action="store_true", help="只读检查向量输出，单一坐标待核时按局部变化选择复查方向")
    diagnostic.add_argument("--finer", action="store_true", help="配合 --sites 对唯一组合的数值待核位置做小步幅复查")
    diagnostic.add_argument("--out", type=Path, help="输出到任务目录之外的新 JSON 文件")
    package = commands.add_parser("export")
    package.add_argument("task")
    package.add_argument("--out", type=Path, required=True)
    package.add_argument("--weights", action="store_true")
    args = parser.parse_args()
    if args.action == "new":
        job = Job.create(args.root, args.profile, args.mode, args.fault,
                         args.paper.read_bytes() if args.paper else None, name=args.name)
        prepare(job.path)
        return
    if not valid_id(args.task) or not (args.root/args.task/"task.json").is_file():
        parser.error("本地任务不存在")
    if args.action == "prepare":
        prepare(args.root/args.task)
    elif args.action == "export":
        from .handoff import archive
        with exclusive_run(args.root/args.task):
            data = archive(Job(args.root/args.task), weights=args.weights)
        with args.out.open("xb") as output:
            output.write(data)
        print(args.out.resolve(), len(data))
    elif args.action == "diagnose":
        if args.directions and any((args.isolate,args.supplement,args.sweep,args.zeros,args.retrace,
                                    args.coordinates,args.increments,args.sites,args.finer)):
            parser.error("--directions 用于单独核对向量输出，请单独运行")
        if args.finer and not args.sites:
            parser.error("--finer 需要配合 --sites 一起运行")
        if args.sites and any((args.isolate, args.supplement, args.sweep, args.zeros, args.retrace,
                               args.coordinates, args.increments)):
            parser.error("--sites 是独立的源代码行检查，请单独运行")
        use_coordinates = args.coordinates or args.increments
        use_retrace = args.retrace or use_coordinates
        use_zeros = args.zeros or use_retrace
        if args.directions:
            from .quality.response_diagnosis import investigate, display
        elif args.finer:
            from .quality.site_followup import investigate, display
        elif args.sites:
            from .quality.site_diagnosis import investigate, display
        elif args.increments:
            from .quality.increment_diagnosis import investigate
        elif args.coordinates:
            from .quality.coordinate_diagnosis import investigate
        elif args.retrace:
            from .quality.retrace_diagnosis import investigate
        elif args.zeros:
            from .quality.zero_diagnosis import investigate
        elif args.sweep:
            from .quality.sweep_diagnosis import investigate
        elif args.supplement:
            from .quality.weak_diagnosis import investigate
        elif args.isolate:
            from .quality.local_diagnosis import investigate
        else:
            from .quality.diagnose import investigate
        from .store import canonical
        if args.out and (args.out.exists() or args.out.resolve().is_relative_to(args.root.resolve())):
            parser.error("请指定任务根目录之外的新文件")
        with exclusive_run(args.root/args.task):
            report=investigate(Job(args.root/args.task))
        if args.out:
            args.out.parent.mkdir(parents=True,exist_ok=True)
            with args.out.open("xb") as f:
                f.write(canonical(report))
        if args.sites or args.directions:
            display(report)
            return
        for r in report["revisions"]:
            print("版本",r["revision"],"梯度一致性",r["status"],"原流程判断",r["earlier_gate"])
            for key,row in r["directions"].items():
                print(" ",key,row["status"],", ".join(row.get("tensors",[])))
            if args.isolate or args.supplement or args.sweep or use_zeros:
                local = r["isolation"]
                print("  独立复查",local["status"],"额外方向",local.get("extra","未完成"),
                      "确认位置",", ".join(local.get("tensors",[])) or "无")
                if "reason" in local:
                    print("  待核原因", local["reason"])
                if args.supplement or args.sweep or use_zeros:
                    extra = r["supplement"]
                    print("  弱梯度补查", extra["status"], "新增方向", extra.get("extra","未完成"),
                          "定位张量", ", ".join(extra["tensors"]) or "无")
                    if "reason" in extra:
                        print("  待核原因",extra["reason"])
                if args.sweep or use_zeros:
                    guided, result = r["alignment"], r["sweep"]
                    print("  引导方向复查", guided["status"], "新增方向", guided.get("extra","未完成"))
                    print("  逐张量复查后的判断", result["status"], "确认位置", ", ".join(result["tensors"]) or "无")
                    if "reason" in result:
                        print("  待核原因", result["reason"])
                    elif result["probes"]:
                        print("  新增方向", result["probes"], "其中证据不足",result["undecided"],
                              "额外前向计算",result["forwards"])
                    else:
                        print("  先前已确认位置，本次未逐张量扫描。")
                if use_zeros:
                    final = r["zeros"]
                    if "reason" in final:
                        print("  零坐标复查待核", final["reason"], "保留上面的测量记录。")
                    else:
                        scan = final["scan"]
                        meaning = {"failed":"两组输入确认失配", "quiet":"未见新警报",
                                   "inconclusive":"线索不足或位置过多"}
                        print("  零坐标复查", meaning[scan["status"]], "新增方向", scan["probes"],
                              "额外前向计算", scan["forwards"])
                        print("  合并后判断", final["status"], "确认位置", ", ".join(final["tensors"]) or "无")
                if use_retrace:
                    result = r["retrace"]
                    if "reason" in result:
                        print("  前向重放待核",result["reason"])
                    else:
                        scan = result["scan"]
                        coords = [r["conditions"][0]["names"][i]+"["+str(j)+"]"
                                  for i,j in scan["coordinates"] or []]
                        print("  前向重放",{"failed":"两个输入下数值失配","quiet":"未发现新线索",
                              "inconclusive":"位置或证据不足"}[scan["status"]],
                              "确认的扁平坐标",", ".join(coords) or "无")
                        print("  综合判断",result["status"],"张量",", ".join(result["tensors"]) or "无")
                        if scan["status"]!="quiet":
                            print("  请对照论文确认该路径是否应当传播梯度。")
                if use_coordinates:
                    details = r["locations"]
                    labels = {"complete":"两次输入中的共同候选均已确认",
                              "partial":"候选超限，以下仅为已确认示例，其余待核",
                              "inconclusive":"没有足够的共同位置证据，保留先前判断",
                              "quiet":"未见需要补查的位置"}
                    print("  同位置复核",labels[details["status"]],details.get("reason",""))
                    if details["confirmed"]:
                        print("  两次输入均确认",", ".join(
                            r["conditions"][0]["names"][i]+"["+str(j)+"]"
                            for i,j in details["confirmed"]))
                if args.increments:
                    inc = r["increments"]
                    if inc["mode"] == "measured":
                        names = r["conditions"][0]["names"]
                        points = ", ".join(f"{names[i]}[{j}]" for i, j in inc["confirmed"])
                        print("  分项复核", "两次输入均确认梯度失配 " + points if points else "证据仍然不足",
                              "新增原函数求值", inc["calls"], "图重放", inc["replays"])
                    elif inc["mode"] == "unavailable":
                        print("  分项复核未完成，保留待核", inc["reason"])
                    else:
                        print("  无符合条件的待核位置，保留原记录。")
                previous = r["prior_evidence"]
                if previous and previous["mechanisms"]:
                    print("  原记录确认的机制",", ".join(previous["mechanisms"]),previous["artifact"])
                if previous and previous["edges"]:
                    print("  原计算图的局部证据",previous["edges"])
        print("此诊断只检查前向与反向是否一致，不改变任务或训练许可。")
    elif args.action == "audit":
        from .training import train
        with exclusive_run(args.root/args.task):
            result = train(Job(args.root/args.task), audit_only=True)
        print(result["metric"], result["value"], result["unit"], result["audit"]["status"])
    elif args.action == "challenge":
        from .workflow import challenge
        print(challenge(args.root/args.task, args.name, variant=args.variant).path)
    elif args.action in ("generate", "run"):
        from .workflow import run
        through = ("generation" if args.action == "generate" else
                   "first_check" if args.first_check else "gate")
        job = run(args.root/args.task, train=getattr(args, "train", False), through=through)
        print(job.state["id"], job.state["status"], job.state["events"][-1]["message"])
    else:
        job = Job(args.root/args.task)
        for item in job.state["events"]:
            print(item["time"], item["stage"], item["status"], item["message"])
        print(job.path, len(job.calls()), "calls")


if __name__ == "__main__":
    main()
