"""Use python -m paperflow.course --help. Only fetch and judge require a network."""
import argparse
import json
from pathlib import Path
import sys

from .execution import inspect_run
from .receipts import pack
from .render import check, write_report
from .report import attempt, evaluate
from .review import LEVELS, REFERENCES, ROOT, MODEL, fetch, read, require, run_level, source_files


def parser():
    cli = argparse.ArgumentParser(description="按课程要求核验复现交付与独立评审")
    sub = cli.add_subparsers(dest="command",required=True)
    c = sub.add_parser("check",help="离线重算随仓库发布的两篇报告")
    c.add_argument("--references",type=Path,help="另行核对外评时的完整参考与输入")
    s = sub.add_parser("score",help="按声明的尝试清单汇总，不发起外评")
    s.add_argument("--plan",required=True,type=Path)
    s.add_argument("--out",required=True,type=Path)
    i = sub.add_parser("inspect",help="检查单次本地运行或解压后的轻量回执")
    for item in (i,s):
        item.add_argument("--allow-receipt",action="store_true",help="显式允许没有权重和数组的轻量回执")
    f = sub.add_parser("fetch",help="联网读取固定版本的作者参考代码")
    j = sub.add_parser("judge",help="使用独立 CLI 模型外评并生成脱敏回执")
    p = sub.add_parser("pack",help="离线整理已有外评原始记录，不重新请求模型")
    for item in (i,j,p):
        item.add_argument("--run",required=True,type=Path)
        item.add_argument("--profile",choices=list(REFERENCES),required=True)
        item.add_argument("--budget-seconds",required=True,type=float)
    for item in (f,j,p):
        item.add_argument("--references",required=True,type=Path)
    for item in (j,p):
        item.add_argument("--work",required=True,type=Path,help="仓库外的专用原始评审目录")
        item.add_argument("--out",required=True,type=Path,help="仅保存评分回执的目录")
        item.add_argument("--model",default=MODEL)
    j.add_argument("--send",required=True,action="store_true",help="同意发送候选源码及参考正文给评审模型")
    return cli


def receipts(args):
    require(not args.work.resolve().is_relative_to(ROOT.resolve()), "请将原始评审记录放在仓库外")
    audit = inspect_run(args.run,profile=args.profile,budget_seconds=args.budget_seconds)
    candidate = source_files(args.run,args.profile,audit)
    args.out.mkdir(parents=True,exist_ok=True)
    for level in LEVELS:
        if args.command=="judge":
            run_level(args.profile,level,candidate,args.references,args.work,args.model)
        record = pack(args.profile,level,candidate,args.references,args.work,args.model)
        path = args.out/(level+".json")
        if path.exists():
            require(read(path)==record, "请使用新目录，已有回执不一致")
        else:
            with path.open("x",encoding="utf8",newline="\n") as f:
                json.dump(record,f,ensure_ascii=False,indent=2)
                f.write("\n")
        print(level,record["receipt_sha256"])


def main(argv=None):
    args = parser().parse_args(argv)
    try:
        if args.command=="inspect":
            row = attempt("inspect",args.profile,args.run,budget=args.budget_seconds,
                          allow_receipt=args.allow_receipt)
            print(json.dumps(row,ensure_ascii=False,indent=2))
            return 0 if row["execution"]["success"] else 1
        if args.command=="fetch":
            fetch(args.references)
            return 0
        if args.command in ("judge","pack"):
            receipts(args)
            return 0
        if args.command=="score":
            data = evaluate(args.plan,allow_receipt=args.allow_receipt)
            write_report(data,args.out)
        else:
            data = check(args.references)
        print("attempts",len(data["attempts"]),"papers",len(data["papers"]))
        print(json.dumps(data["overall"],ensure_ascii=False,allow_nan=False))
        return 0
    except (ValueError,TypeError,KeyError,OSError,RuntimeError,AttributeError,ArithmeticError) as exc:
        print("无法完成课程核验",exc,file=sys.stderr)
        return 2


if __name__=="__main__":
    sys.exit(main())
