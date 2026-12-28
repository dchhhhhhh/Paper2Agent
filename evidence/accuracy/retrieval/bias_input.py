"""Map original course cache layout to the pre-registered section-bias input schema."""
import argparse
import math
from pathlib import Path

from paperflow.catalog import read
from paperflow.store import canonical, signature
from .course import CASES, paper
from .metrics import check


def adapt(raw, original):
    scores = raw["scores"]
    check(raw["info"] == original and set(raw) == {"info", "digest", "scores"}
          and "digest" not in original and raw["digest"] == signature(scores),
          "Original course metadata or scores differ")
    check(len(scores) == 6 and all(len(row) == original["passages"]
          and all(type(x) in (int, float) and math.isfinite(x) for x in row) for row in scores),
          "Invalid course matrix")
    return dict(raw, info=dict(original, digest=raw["digest"]))


def export(folder, dest):
    check(folder.resolve() != dest.resolve(), "Choose a different directory")
    matrices = {}
    for key in CASES:
        raw = read(folder/(key+".json"))
        *_, original = paper(key)
        matrices[key] = canonical(adapt(raw, original))
    dest.mkdir(parents=True, exist_ok=False)
    for key, buffer in matrices.items():
        with (dest/(key+".json")).open("xb") as file:
            file.write(buffer)
        before, after = read(folder/(key+".json")), read(dest/(key+".json"))
        check(after["info"].pop("digest") == before["digest"] and after == before, "Projection changed")
        print(key, "all rows verified")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    export(args.cache, args.out)
