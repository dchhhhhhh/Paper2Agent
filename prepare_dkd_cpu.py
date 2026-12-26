"""Stage only the four pinned DKD resources from local files, without extracting arbitrary paths."""
import argparse
import hashlib
import json
from pathlib import Path
import tarfile

ROOT = Path(__file__).resolve().parent
BASE = ROOT/"examples/reproducebench/dkd/materials"
PACKAGE = "85cd44d02ba6437773c5bbd22e183051d648de2e7d6b014e1ef29b855ba677a7"
FILES = {
    "paper.pdf": json.loads((ROOT/"evidence/dkd_step/generated/manifest.json").read_bytes())["paper_sha256"],
    "resnet32x4_vanilla/ckpt_epoch_240.pth": "22aa12e2b632b19ddde155ccf2388671842ddd304824b3095e0a7fff364beb4f",
    "cifar-100-python/train": "735e79b04f092ca3d2e6d07f368c0a7d70d48c48d28865950cc24454cf45129b",
    "cifar-100-python/test": "4b67687d9933c4db8f0831104447f15b93774f4f464bd0516f0f0f2ac83b7864",
}


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def stage(root, name, content):
    if hashlib.sha256(content).hexdigest() != FILES[name]:
        raise ValueError("Unexpected source bytes for " + name)
    target = root/name
    if target.exists():
        if digest(target) != FILES[name]:
            raise ValueError("Different local file, refusing to replace " + name)
        return
    target.parent.mkdir(parents=True, exist_ok=True)
    with target.open("xb") as stream:
        stream.write(content)


def prepare(root, archive=None, teacher=None, paper=None):
    if archive:
        if digest(archive) != PACKAGE:
            raise ValueError("Unexpected CIFAR-100 archive")
        with tarfile.open(archive,"r:gz") as f:
            for name in ("cifar-100-python/train","cifar-100-python/test"):
                entry = f.getmember(name)
                if not entry.isfile():
                    raise ValueError(name)
                with f.extractfile(entry) as member:
                    stage(root,name,member.read())
    if teacher:
        stage(root,"resnet32x4_vanilla/ckpt_epoch_240.pth",teacher.read_bytes())
    if paper:
        stage(root,"paper.pdf",paper.read_bytes())
    return {k:("missing" if not (root/k).is_file() else
               "verified" if digest(root/k)==v else "mismatch") for k,v in FILES.items()}


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for key in ("archive","teacher","paper"):
        cli.add_argument("--"+key,type=Path)
    status = prepare(BASE,**vars(cli.parse_args()))
    print(json.dumps(status,indent=2))
    raise SystemExit(0 if set(status.values())=={"verified"} else 2)
