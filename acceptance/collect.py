"""Collect small, newly generated receipts from either independent CPU kit."""
from pathlib import Path
import hashlib
import importlib.metadata as metadata
import json
import math
import platform
import sys
import zipfile


def require(ok, text):
    if not ok:
        raise ValueError(text)


def collect(case):
    profile = {"traffic96":"itransformer", "dkd":"dkd"}[case]
    base = Path(case).resolve()
    root = base/"replay/independent"
    require(root.resolve().is_relative_to(base), "Unexpected output location")
    files = {}

    def read(file, name):
        require(file.resolve().is_relative_to(base) and not file.is_symlink()
                and file.stat().st_size < 8_000_000, name)
        files[name] = file.read_bytes()
        return files[name]

    meta = json.loads(read(base/"manifest.json","manifest.json"))
    require(meta["profile"] == profile,"Wrong kit")
    def include(name):
        return read(root/name, name)
    task = json.loads(include("task.json"))
    result = json.loads(include("artifacts/result.json"))
    audit = result["audit"]
    require(task["id"]=="independent" and task["profile"]==profile and task["status"]=="completed"
            and result["status"]==audit["status"]=="verified", "Complete train and audit first")
    for item in ("inputs.json","spec.json","r0.json","r0.source.json","r0.checks.json","permit.json"):
        include("artifacts/"+item)
    require(hashlib.sha256(include("artifacts/r0.py")).hexdigest()==meta["model_sha256"]
            == result["model_sha256"] and hashlib.sha256(files["artifacts/permit.json"]).hexdigest()
            ==result["permit_sha256"], "Different source or permit")
    if case=="dkd":
        folder="cpu"
        logs=["inputs.json","frozen.json","progress.json","workflow.jsonl","verification.json"]
        require(result["epochs"]==1 and audit["updates"]==782 and audit["train_samples"]==50000
                and result["test_count"]==audit["count"]==10000 and audit["teacher_unchanged"]
                and audit["student_changed"] and result["metric"]=="Top-1", "Incomplete DKD")
        measured=100*audit["correct"]/10000
    else:
        number=json.loads(include("training/current.json"))["attempt"]
        folder=f"attempt-{number:03d}"
        logs=["training.jsonl","metrics.json","release.json"]
        require(result["epochs"]==10 and audit["test_shape"]==[3413,96,862]
                and result["test_count"]==audit["test_elements"]==3413*96*862
                and result["metric"]=="MSE", "Incomplete Traffic")
        measured=audit["test_sse"]/audit["test_elements"]
    require(folder==result["folder"] and all(math.isclose(measured,result[k],abs_tol=1e-10)
            for k in ("reported","value")), "Inconsistent score")
    for name in logs:
        data=include("training/"+folder+"/"+name)
        require(hashlib.sha256(data).hexdigest()==result["files"][name], "Changed "+name)
    env=dict(os=platform.system(), release=platform.release(), cpu=platform.machine(),
             python=platform.python_version(), packages={n:metadata.version(n)
              for n in ("torch","numpy","scipy","pandas","scikit-learn","pypdf")})
    target=Path(case+"-receipt.zip")
    with zipfile.ZipFile(target,"x",zipfile.ZIP_DEFLATED) as z:
        for name, body in files.items():
            z.writestr(name,body)
        z.writestr("environment.json",json.dumps(env,indent=2))
    print(target, result["metric"],measured,"Check for private paths before sharing.")


if __name__ == "__main__":
    collect(sys.argv[1])
