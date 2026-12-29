"""Check the cost of repeated text, adjacent overlap, control and selection constraints."""
import unittest

from paperflow.quality import focus
from evidence.accuracy.retrieval.focus_study import coverage, questions, verify, render


class CappedReading(unittest.TestCase):
    def setUp(self):
        self.positions = [(1,0),(1,96)]+[(p,0) for p in range(2,16)]
        self.lens = [130]*16
        self.args = self.positions, self.lens, "m"*9+"e"*6+"m", [0]*16, list(range(15))

    def test_same_page_overlaps_but_next_page_does_not(self):
        start = focus.refine(*self.args, "J")
        end = focus.refine(*self.args, "O")
        self.assertEqual(start["changes"], [])
        self.assertEqual(coverage(self.args, "J", start)["unique"], 1950-34)
        self.assertEqual(end["changes"], [
            dict(remove=0, add=15, gain=34*12, extra_words=34, saved=0)])
        self.assertEqual(coverage(self.args, "O", end)["unique"], 1950)

    def test_higher_reward_wins_on_shared_positions(self):
        self.args[3][0] = 4
        result = focus.refine(*self.args, "P")
        self.assertEqual(result["changes"], [
            dict(remove=1, add=15, gain=34*12, extra_words=34, saved=0)])
        self.assertEqual(coverage(self.args, "P", result)["experiment"], 6)

    def test_no_longer_window_even_with_higher_density(self):
        self.lens[:15] = [95]*15
        self.args[3][-1] = 8
        self.assertFalse(focus.refine(*self.args, "M")["changes"])

    def test_method_quota_and_short_document(self):
        args = ([(i+1,0) for i in range(22)], [88]*22, "m"*9+"e"*6+"m"*7, [0]*22, list(range(15)))
        for arm,e in (("P",6),("M",3)):
            result = focus.refine(*args,arm)
            self.assertEqual(coverage(args,arm,result)["experiment"], e)
        self.assertEqual(focus.refine([(1,0)], [19], "o", [2], [0], "M")["selected"], [0])

    def test_invalid_inputs(self):
        for field,value in ((0, [(1,i) for i in range(16)]), (1,[131]*16),
                            (2,"x"*16), (3,[float("nan")]*16), (4,[0]*15), (5,"?")):
            with self.subTest(field=field), self.assertRaises(ValueError):
                args = [*self.args, "O"]
                args[field] = value
                focus.refine(*args)

    def test_course_text_only_frozen_features(self):
        costs = verify(render())
        self.assertEqual(len(costs), 4)
        for name,args in questions():
            book = costs[name]
            for k in focus.VARIANTS:
                self.assertEqual(book[k]["slots"], 15)
                self.assertLessEqual(book[k]["cost"], book["J"]["cost"])
                self.assertLessEqual(book[k]["unique"], book[k]["cost"])
                self.assertGreaterEqual(book[k]["method"], min(9,book["J"]["method"]))
