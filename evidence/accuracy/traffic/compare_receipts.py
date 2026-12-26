"""Optional Git comparison of the frozen fits before and after the receipt fix."""
from __future__ import annotations

import argparse
from hashlib import sha256
from io import BytesIO
from pathlib import Path
import subprocess
from zipfile import ZipFile


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
BEFORE = "e3f4653e1614dcfb28c01c8106f2fe0e2e678778"
FIXED = "3ea42b826ee6e1b0df0c990d01b0c4c00a69a8e836c7be341659cd6818c5c073"
CODE = "paperflow/quality/traffic_eval.py"
PREFIX = "evidence/accuracy/traffic/"


def records():
    for seed in (2026,2027,2028):
        for name in ("inputs.json","train.npy","train.json","validation.npy","validation.json","fit.json"):
            yield f"readout/{seed}/{name}"
    for name in ("inputs.json","v-2026.json","v-2027.json","v-2028.json","calibration.json"):
        yield "ensemble/"+name


def digest(raw):
    return sha256(raw).hexdigest().encode("ascii")


def validate(original, current, mappings):
    expected = original
    for before,after in mappings.items():
        expected = expected.replace(before,after)
    if current != expected:
        raise ValueError("Changes other than the scorer digest or its dependent digests")
    if original!=current:
        mappings[digest(original)] = digest(current)


def compare(path):
    source = (ROOT/CODE).read_bytes()
    if digest(source).decode("ascii")!=FIXED:
        raise ValueError("Compare against the recorded receipt fix only")
    # Using the original objects keeps this check independent of the working tree's old files.
    data = subprocess.check_output(["git","archive","--format=zip",BEFORE,CODE,
                                   *[PREFIX+s for s in records()]],cwd=ROOT)
    compared = []
    with ZipFile(BytesIO(data)) as original:
        mappings = {digest(original.read(CODE)):digest(source)}
        for name in records():
            actual = (path/name).read_bytes()
            old = original.read(PREFIX+name)
            if name.endswith(".npy"):
                if actual!=old:
                    raise ValueError("Moment matrix differs "+name)
            else:
                try:
                    validate(old,actual,mappings)
                except ValueError as e:
                    raise ValueError(name) from e
            compared.append(name)
    if len(mappings)!=18 or len(compared)!=23:
        raise ValueError("Incomplete set of old and new fingerprints")
    return compared


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root",type=Path,default=HERE)
    args = p.parse_args()
    result = compare(args.root)
    print("Verified",len(result),"files. Only scorer and dependent digests changed since",BEFORE)
