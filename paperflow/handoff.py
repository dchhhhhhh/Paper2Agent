"""Allowlisted, offline reproduction kit. Never walk a user's run directory."""
from __future__ import annotations

import hashlib
import io
import zipfile

from .catalog import ROOT, rel, sha
from .presentation import markdown
from .store import canonical
from .training import current
from .validation import permit

SHARED = ("task_input", "task_families", "metric_contract", "run_experiment", "paper_analysis",
          "paper_search", "verification_planner", "verification_trial")
LOCAL = ("__init__", "catalog", "generation", "operators", "reading", "store", "training",
         "validation", "worker", "workflow", "differential", "reconnect")
EXTERNAL = {"paper", "series", "test_data", "train_data", "teacher_weights"}


def archive(job, *, weights=False):
    release = permit(job)
    if release != job.get("permit.json"):
        raise ValueError("未通过训练前复核")
    selected = release["revision"]
    p = job.profile
    entries = {}
    files = {}
    allowed = SHARED + (("experiment_runner", "method_checks", "residual_check", "traffic_baseline",
                         "verify_run") if p.key == "itransformer" else (
                         "distillation_generate", "distillation_step", "dkd_cpu", "verify_dkd_cpu",
                         "evidence/dkd_step/oracle"))
    include = [ROOT/(name+".py") for name in allowed]
    include.extend(ROOT/"paperflow"/(name+".py") for name in LOCAL)
    include.extend([ROOT/"paperflow/releases.json", ROOT/"requirements.txt"])
    if p.key == "itransformer":
        include.append(ROOT/"examples/itransformer_traffic/materials/itransformer_loader/LICENSE")
    pins = job.get("inputs.json")["files"]
    for key, path in p.required().items():
        if key in EXTERNAL:
            files[key] = {"path": rel(path), "sha256": pins[key]["sha256"]}
        else:
            include.append(path)
    for item in include:
        entries[rel(item)] = item.read_bytes()
    entries["reproduce.py"] = (ROOT/"paperflow/portable.py").read_bytes()
    entries["model_call.py"] = b'def invoke_model(**kwargs):\n    raise RuntimeError("Offline reproduction only")\n'
    entries["model.py"] = job.file(f"r{selected}.py").read_bytes()
    entries["program.json"] = job.file(f"r{selected}.json").read_bytes()
    entries["spec.json"] = job.file("spec.json").read_bytes()
    entries["report.md"] = markdown(job).encode()
    for i in range(selected+1):
        for ext in ([".py", ".json", ".checks.json", ".source.json"] + ([".diff"] if i else [])):
            name = f"r{i}"+ext
            entries["record/"+name] = job.file(name).read_bytes()
    entries["record/permit.json"] = job.file("permit.json").read_bytes()
    if job.has("result.json"):
        entries["record/result.json"] = job.file("result.json").read_bytes()
        result = job.get("result.json")
        out = current(job)
        light = (("training.jsonl", "release.json", "metrics.json") if p.key == "itransformer" else
                 ("inputs.json", "workflow.jsonl", "frozen.json", "progress.json", "verification.json"))
        if weights:
            light += ("best.pt" if p.key == "itransformer" else "student.pt",)
        for name in light:
            if sha(out/name) != result["files"][name]:
                raise ValueError("实测产物与记录不一致 " + name)
            entries["record/training/"+name] = (out/name).read_bytes()
    elif weights:
        raise ValueError("任务尚未完成，不能导出权重")
    source = ("Traffic CSV 可从 https://huggingface.co/datasets/thuml/Time-Series-Library/resolve/main/"
              "traffic/traffic.csv 取得。" if p.key == "itransformer" else
              "CIFAR-100 Python 版见 https://www.cs.toronto.edu/~kriz/cifar-100-python.tar.gz ，"
              "另需 resnet32x4_vanilla 对应的 ckpt_epoch_240.pth。"
              "可从 https://github.com/megvii-research/mdistiller/releases/download/checkpoints/"
              "cifar_teachers.tar 中取出。")
    material_table = "\n".join(f"- {row['path']}  SHA-256 {row['sha256']}" for row in files.values())
    guide = (f"# {p.title} 独立复现包\n\n范围为{p.scope}。解压到新目录，进入该目录后使用 Python 3.12。"
             "无须原仓库和模型账户。模型调用入口已关闭。\n\n"
             "1. 用 python reproduce.py inspect 检查包内文件。清单用于发现传输损坏，运行前仍须信任来源。\n"
             "2. 安装 CPU 版 PyTorch 与依赖。执行 python -m pip install -r requirements.txt 。\n"
             "3. 将下列材料放入对应相对路径，或将这些原文件放入一个文件夹并执行 "
             "python reproduce.py stage --materials 材料文件夹 。也可以用已准备好数据的仓库根目录。\n"
             "4. 执行 python reproduce.py check 重新从计算图构建源码并运行两组实际检查。"
             "执行 python reproduce.py train 完成本机规模训练，再用 python reproduce.py audit 复算新结果。\n\n"
             f"原论文 {p.public()['paper']} 。{source}\n\n{material_table}\n\n"
             "model.py 为已通过验证的实现。program.json 保存模型选择的运算。"
             "record 和 report.md 属于导出前任务，独立运行产生的新结果位于 replay 目录。"
             "核对原始训练产物可使用 record/result.json 中的指纹。仓库未分发训练数据、外部权重或预测数组。"
             "DKD 允许从检查点续跑，窄版 Traffic 中断后重新训练。"
             "同一平台和随机种子更便于比较，不同 CPU 环境可能产生数值差异。\n")
    entries["README.md"] = guide.encode()
    hashes = {k: hashlib.sha256(v).hexdigest() for k,v in entries.items()}
    entries["manifest.json"] = canonical(dict(profile=p.key, model_sha256=release["model_sha256"],
                                              materials=files, included=hashes))
    stream = io.BytesIO()
    with zipfile.ZipFile(stream, "w", compression=zipfile.ZIP_DEFLATED) as output:
        for key in sorted(entries):
            output.writestr(key, entries[key])
    return stream.getvalue()
