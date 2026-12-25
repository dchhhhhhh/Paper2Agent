"""The diagnostic must be read-only and restricted to the verification program."""
from unittest import TestCase
import sys

from verification_returns import observe_returns


def plain(subject):
    import torch
    signed=torch.tensor([[1.0,1.0,0.0],[-1.0,0.0,-1.0]])
    pair=subject(2)
    return "passed",str(pair)


def boom(subject):
    raise RuntimeError("expected")


class TraceTests(TestCase):
    def test_captures_sign_distribution_not_external_computation(self):
        scope={}
        exec("def external(x):\n    return ('failed','foreign')",scope)
        target=scope["external"]
        actual,trace=observe_returns(plain,target)
        self.assertEqual(actual,plain(target))
        self.assertEqual(trace["errors"],0)
        self.assertEqual([e["function"] for e in trace["events"]],["plain"])
        data=trace["events"][0]["fields"]["signed"]
        self.assertEqual(data["leading"][0]["negative"],0)
        self.assertEqual(data["leading"][1]["negative"],2)
        self.assertEqual(data["all"]["zero"],2)
        self.assertIsNone(sys.getprofile())

    def test_never_discards_a_profiler(self):
        before=sys.getprofile()
        def profiler(*args):
            pass
        sys.setprofile(profiler)
        try:
            with self.assertRaises(RuntimeError):
                observe_returns(plain,None)
            self.assertIs(sys.getprofile(),profiler)
        finally:
            sys.setprofile(before)

    def test_restores_after_error_and_reports_cap(self):
        with self.assertRaisesRegex(RuntimeError,"expected"):
            observe_returns(boom,None)
        self.assertIsNone(sys.getprofile())
        _,trace=observe_returns(plain,int,cap=0)
        self.assertEqual(trace["omitted"],1)
        self.assertEqual(trace["events"],[])
