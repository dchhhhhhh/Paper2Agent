"""Entry point copied into an exported kit as reproduce.py. No online generation."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil


def sha(path):
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def verify(root):
    manifest = json.loads((root/"manifest.json").read_bytes())
    for name, expected in manifest["included"].items():
        path = (root/name).resolve()
        if not path.is_relative_to(root) or not path.is_file() or sha(path) != expected:
            raise ValueError("包内文件缺失或版本不一致 " + name)
    if sha(root/"model.py") != manifest["model_sha256"]:
        raise ValueError("模型指纹与任务不符")
    return manifest


def stage(root, manifest, folder):
    if not folder.is_dir():
        raise ValueError("需要一个材料目录")
    for row in manifest["materials"].values():
        target = (root/row["path"]).resolve()
        if not target.is_relative_to(root):
            raise ValueError("材料路径越界")
        if not target.exists():
            paths = [folder/row["path"], folder/target.name, folder/target.parent.name/target.name]
            src = next((p for p in paths if p.is_file() and sha(p) == row["sha256"]), None)
            if not src:
                raise FileNotFoundError("需要相符的材料 " + row["path"])
            target.parent.mkdir(parents=True, exist_ok=True)
            with src.open("rb") as f, target.open("xb") as g:
                shutil.copyfileobj(f,g)
        if sha(target) != row["sha256"]:
            raise ValueError("材料不匹配，未覆盖 " + target.name)
        print("OK", target.name)


def execute(root, manifest, action):
    from paper_analysis import read_paper
    from task_input import load_plan
    from verification_planner import validate
    from paperflow.catalog import read
    from paperflow.generation import publish
    from paperflow.operators import lower, PARTS
    from paperflow.reading import input_check
    from paperflow.store import Job
    from paperflow.training import train
    from paperflow.workflow import run
    from run_experiment import exclusive_run
    key = manifest["profile"]
    folder = root/"replay"/"independent"
    if action == "audit":
        result = train(Job(folder), audit_only=True)
        print(result["metric"], result["value"], result["audit"]["status"])
        return
    if not (folder/"task.json").is_file():
        Job.create(folder.parent, key, name=folder.name)
    with exclusive_run(folder):
        job = Job(folder)
        if not input_check(job):
            raise ValueError(job.state["issues"])
        if not job.has("r0.source.json"):
            spec = read(root/"spec.json")
            profile = job.profile
            pages = read_paper(load_plan(profile.card))
            validate(spec, pages)
            spec.update(inputs_sha256=job.token("inputs.json"), origin="portable")
            job.put("spec.json", spec)
            graph = read(root/"program.json")
            if lower(profile, graph).encode() != (root/"model.py").read_bytes():
                raise ValueError("计算图和模型不匹配")
            publish(job, graph, 0, PARTS[key], origin="portable")
        if job.token("r0.py") != manifest["model_sha256"]:
            raise ValueError("本地重放目录已被其他版本占用")
    job = run(folder, through="first_check", train=action=="train")
    if job.state["status"] not in ("eligible", "completed"):
        raise ValueError(job.state["events"][-1]["message"])
    print(job.state["status"], job.token("r0.py"))
    if job.state["result"]:
        result = job.state["result"]
        print(result["metric"], result["value"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("inspect", "stage", "check", "train", "audit"))
    parser.add_argument("--materials", type=Path)
    args = parser.parse_args()
    root = Path(__file__).resolve().parent
    manifest = verify(root)
    print(manifest["profile"], len(manifest["included"]), "verified files")
    if args.action == "stage":
        if not args.materials:
            parser.error("--materials is required")
        stage(root, manifest, args.materials)
    elif args.action != "inspect":
        execute(root, manifest, args.action)
