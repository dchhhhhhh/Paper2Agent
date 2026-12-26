"""Protocol checks based on small analytical functions, no study fixtures."""
from contextlib import contextmanager
import unittest

import torch

from paperflow.quality import isolate as e


def pair(a, b):
    def datum(status, found):
        return dict(root=dict(status=status), found=found)
    return [dict(seed=seed, precision_ok=True, C=datum(*a), D=datum(*b)) for seed in (7009, 52099)]


bad = ("failed", [0])
unknown = ("inconclusive", None)
ok = ("passed", None)


@contextmanager
def build(seed):
    x = torch.tensor([1., 2.], dtype=torch.double, requires_grad=True)
    y = torch.tensor([3., 4.], dtype=torch.double, requires_grad=True)
    before = [x.detach().clone(), y.detach().clone()]
    def f():
        return (x.detach().square() + y).sum()
    yield f, (x, y)
    if not all(torch.equal(a, b) for a, b in zip(before, [x, y])):
        raise AssertionError("Changed parameter value")


class IsolateTests(unittest.TestCase):
    def test_separate_and_complement(self):
        result = e.inspect(pair(bad, unknown), 2, build)
        self.assertEqual(result["found"], [0])
        self.assertEqual(result["extra"], 8)
        for row in result["checks"]:
            tests = row["measurements"]
            self.assertEqual([r["status"] for r in tests], ["failed", "passed"])
            self.assertEqual(tests[0]["tests"][0]["direction"], row["seed"]+819191)

    def test_conflict(self):
        for rows, status in ((pair(ok, ok), "passed"), (pair(bad, ok), "inconclusive"),
                             (pair(ok, unknown), "inconclusive"), (pair(unknown, unknown), "inconclusive")):
            self.assertEqual(e.inspect(rows, 2, None)["status"], status)
        uncertain = pair(bad, bad)
        uncertain[0]["precision_ok"] = False
        self.assertEqual(e.inspect(uncertain, 2, None)["status"], "inconclusive")

    def test_spurious_suspect_and_missed_fault(self):
        wrong = ("failed", [1])
        for rows in (pair(wrong, bad), pair(wrong, wrong)):
            resp = e.inspect(rows, 2, build)
            self.assertEqual(resp["status"], "failed")
            self.assertIsNone(resp["found"])
            self.assertEqual(resp["extra"], 8)

    def test_invalid_or_excessive(self):
        rows = pair(bad, ("failed", [1, 2, 3, 4]))
        self.assertEqual(e.propose(rows, 7), ("failed", []))
        with self.assertRaises(ValueError):
            e.propose(rows, 3)
        rows[1]["seed"] = rows[0]["seed"]
        with self.assertRaises(ValueError):
            e.propose(rows, 7)

    def test_entire_set_affected(self):
        @contextmanager
        def scalar(seed):
            x = torch.tensor([3.], requires_grad=True, dtype=torch.double)
            yield lambda: x.detach().sum(), [x]

        r = e.inspect(pair(bad, bad), 1, scalar)
        self.assertEqual((r["found"], r["extra"]), ([0], 4))
