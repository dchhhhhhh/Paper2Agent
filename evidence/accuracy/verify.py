"""Recompute the published comparisons. This entry point never trains, writes or calls a model API."""
from __future__ import annotations

import argparse
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[2]
GROUPS = {
    "agent": [
        ("p0_live.check", "两条原始复现任务与训练许可"),
        ("accuracy.paths.audit", "46 个计算图与训练导数"),
        ("accuracy.paths.review", "局部重连、等价改写和修改上限"),
        ("accuracy.transfer.score", "跨接口的方向导数"),
        ("accuracy.transfer.confirm_score", "多处故障定位"),
        ("accuracy.transfer.challenge_score", "平衡方向对照"),
        ("accuracy.transfer.isolate_score", "张量逐个复查"),
        ("accuracy.transfer.local_score", "弱信号补查"),
        ("accuracy.transfer.aligned_score", "相同测量次数下随机与梯度引导方向的定位"),
        ("accuracy.transfer.sweep_score", "逐张量筛查和历史回归"),
        ("accuracy.transfer.zero_score", "零坐标复查与真实驻点对照"),
        ("accuracy.transfer.retrace_score", "反向非零时的独立坐标测量"),
        ("accuracy.transfer.midpoint_score", "邻近步长复查及解析控制"),
        ("accuracy.transfer.sparse_score", "同一张量多处失配与双向循环单元对照"),
        ("accuracy.transfer.curvature_score", "两侧斜率、循环网络新位置与不光滑对照"),
        ("accuracy.transfer.increment_score", "逐项算变化与双分支弱信号对照"),
        ("accuracy.transfer.response_score", "四个向量接口在不同方向上的定位与误报"),
        ("accuracy.transfer.unit_score", "24 个新位置的输出缩放、偏移与尖点误报"),
        ("accuracy.transfer.coherence_score", "复核初检提前停止的风险与完整向量的得失"),
        ("accuracy.transfer.shape_score", "用多步长区分大曲率和折点并复核误报与损失"),
        ("accuracy.transfer.sites_score", "定位源码行、双断点与歧义对照"),
        ("accuracy.transfer.internal_score", "四种模型内部的早晚断点与历史待核补测"),
        ("accuracy.local_check", "四条已存任务的八份实现"),
        ("accuracy.sweep_cli", "八份已存实现的逐张量复查及原始许可"),
        ("accuracy.zeros_cli", "八份已存实现的零坐标测量与位置复查"),
        ("accuracy.retrace_cli", "前向重放与已存四条任务的逐版本读数"),
        ("accuracy.coordinate_cli", "超出完整定位范围后逐个交叉核对位置"),
        ("accuracy.increment_cli", "原任务的分项复核及八份实现的适用条件"),
    ],
    "reader": [
        ("accuracy.retrieval.metrics", "按论文分组的证据检索与排序选择"),
        ("accuracy.retrieval.ablation_check", "注意力、等权、本段和线性排序的配对差异"),
        ("accuracy.retrieval.course_check", "四篇课程论文的候选顺序与短语覆盖"),
        ("accuracy.retrieval.section_score", "按章节查找的覆盖变化和普通问题的退步"),
        ("accuracy.retrieval.bias_check", "分题型与统一章节偏移的拟合、逐题得失和课程复核"),
        ("accuracy.retrieval.first_score", "初读目录、逐篇词数上限和跨任务证据覆盖"),
        ("accuracy.retrieval.focus_study", "方法优先目录逐词复核与课程原文得失"),
    ],
    "traffic": [
        ("accuracy.traffic.score", "Traffic 选型、测试误差、组合预测和分段波动"),
        ("accuracy.traffic.sensors", "两个确认种子上全部 862 个传感器的误差分布"),
        ("accuracy.traffic.readout", "训练集输出层拟合和独立测试"),
        ("accuracy.traffic.single_replay", "自动重连任务的同种子重放"),
        ("accuracy.traffic.single_refit", "重拟合输出层后的单模型预测与逐窗口计分"),
        ("accuracy.traffic.replay_score", "第六轮共享断点与末四轮验证对照"),
        ("accuracy.traffic.replay_state", "恢复后逐一核对权重、Adam 和随机状态"),
    ],
    "dkd": [
        ("accuracy.dkd.score", "DKD 第 5、20 轮全部分类比较"),
        ("accuracy.dkd.student_replay", "DKD 交付模型与对照组的逐项重放"),
        ("accuracy.dkd.budget", "第 24 轮学习率分支与配对计分"),
        ("accuracy.dkd.mirror_score", "镜像拟合与推理的四种配对条件"),
        ("accuracy.dkd.adjust_score", "原始学生仅调整最后一层"),
        ("accuracy.dkd.raw_score", "原始学生交付与同视图条件逐图比较"),
        ("accuracy.dkd.head_score", "两个分类层更新方向与官方标签"),
        ("accuracy.dkd.reshuffle_score", "仅更换末四轮训练顺序和增强"),
        ("accuracy.dkd.horizon", "两个训练时长与末段学习率的配对比较"),
        ("accuracy.dkd.length_score", "第 60 轮末段长短与分类层逐图对照"),
        ("accuracy.dkd.overlap", "调整分类层和翻转推理的逐图重合与互补"),
        ("accuracy.dkd.teacher_score", "冻结教师与四种学生做法的共同错例及前五名"),
    ],
}


def commands(groups, official=False, width=False):
    for section in groups:
        for module, label in GROUPS[section]:
            yield "evidence."+module, label, ["--official"] if official and section=="dkd" else []
        if width and section=="agent":
            yield "evidence.accuracy.width.check", "真实执行多宽度验证样例", []


def verify(jobs, *, verbose=False):
    success=total=0
    for module, label, options in jobs:
        total+=1
        command=[sys.executable,"-B","-X","utf8","-m",module,*options]
        # Execute in fresh interpreters to keep random state, thread settings and
        # module-level caches from leaking between independent checks.
        report=subprocess.run(command, cwd=ROOT, capture_output=True, encoding="utf8", errors="replace")
        passed=report.returncode==0
        success+=int(passed)
        print("通过" if passed else "失败",label,flush=True)
        if verbose or not passed:
            print(" ".join(["python",*command[1:]]),flush=True)
            for text in (report.stdout,report.stderr):
                if text.strip():
                    print(text.rstrip(),flush=True)
    print(f"核对通过 {success}/{total} 个检查程序。重复执行不增加实验样本数。")
    return 0 if total and total==success else 1


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--group",choices=tuple(GROUPS),action="append",
                        help="Only run requested groups. All are required by default.")
    parser.add_argument("--official",action="store_true",help="Also check locally staged CIFAR-100 labels")
    parser.add_argument("--width",action="store_true",help="Also replay width verifiers on CPU using PyTorch")
    parser.add_argument("--verbose",action="store_true")
    args=parser.parse_args()
    groups=list(dict.fromkeys(args.group or GROUPS))
    if args.official and "dkd" not in groups or args.width and "agent" not in groups:
        parser.error("Include dkd for --official and agent for --width")
    sys.exit(verify(commands(groups,args.official,args.width),verbose=args.verbose))
