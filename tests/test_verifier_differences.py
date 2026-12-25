"""Check hints and their limits independently from the programs that produced them."""
from unittest import TestCase

from verification_differences import compare_returns, split_dimension, structural_changes


def tensor(x):
    return dict(shape=[2,5],leading=[dict(lo=v,hi=v,zero=0,negative=int(v<0)*5,
                                          positive=int(v>0)*5) for v in (1,x)])


class DifferenceTests(TestCase):
    def test_shape_named_local_does_not_hide_sign_reversal(self):
        a=dict(shape=[-1,17],value=tensor(1))
        b=dict(shape=[-1,17],value=tensor(-1))
        hits=list(structural_changes(a,b))
        self.assertEqual(hits,[dict(kind="sign",path=["value"],leading=1,before=1,after=-1,elements=5)])

    def test_scaling_mixed_sign_and_ordinary_values_do_not_report_constant_flip(self):
        for other in (tensor(-2),tensor(1)):
            self.assertEqual(list(structural_changes(tensor(1),other)),[])
        other=tensor(-1)
        other["leading"][1].update(positive=1,negative=4,hi=1)
        self.assertEqual(list(structural_changes(tensor(1),other)),[])

    def test_only_one_adjacent_split_preserving_size(self):
        self.assertEqual(split_dimension([3,12,5],[3,3,4,5]),[1])
        self.assertEqual(split_dimension([3,12,5],[3,5,4,3]),[])
        self.assertEqual(split_dimension([3,12,5],[3,2,4,5]),[])

    def test_traces_with_different_occurrence_counts_expose_ambiguity(self):
        def event(n):
            return dict(function="summary",first=8,fields={"records":[{"x":i} for i in range(n)]})
        result=compare_returns(dict(events=[event(1)]),dict(events=[event(2),event(2)]))
        self.assertEqual(result["aligned"],1)
        self.assertEqual(result["only_right"],1)
        self.assertEqual(result["signals"][0]["calls"],[1,2])
        self.assertEqual(result["signals"][0]["kind"],"cardinality")
