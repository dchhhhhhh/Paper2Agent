"""Confirm that the original QASPER label bytes stayed fixed across JSON round trips."""
import argparse
import json
from pathlib import Path

from evidence.paper_search.qasper import labels
from paperflow.store import signature
from . import cache

# Digests of the complete ordered [paper, question, labels] sequences
# obtained before changing tuples to JSON lists at 0fb4875.
EXPECTED = {
    "train": (2593, 2098, 1861, "241be859ae71a8e3d2574ab03fce81a08dd97d92be695b5d3ed66ba1d01d0494"),
    "dev": (1005, 888, 800, "f19c073de2af8800e28dcf8f7e0ceb4f59a422002ad0e16ee9f54cd9e833be77"),
}


def audit(archive):
    for split, expected in EXPECTED.items():
        ordered = []
        for uid, doc in cache.load(archive, split).items():
            positions = {s: i for i, s in enumerate(cache.texts(doc))}
            for q in doc["qas"]:
                result = labels(q["answers"], positions)
                if result != json.loads(json.dumps(result)):
                    raise ValueError("Label structure changes across JSON round trips")
                ordered.append([uid, q["question_id"], result])
        actual = (len(ordered), sum(bool(r["any_of"]) for _, _, r in ordered),
                  sum(bool(r["sets"]) for _, _, r in ordered), signature(ordered))
        if actual != expected:
            raise ValueError("An original label, question or ordering changed")
        print(split, *actual)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, required=True)
    audit(parser.parse_args().archive)
