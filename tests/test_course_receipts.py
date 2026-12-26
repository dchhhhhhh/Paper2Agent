import unittest
import random

from evidence.accuracy.retrieval import course_check as check
from paper_search import allocate, combine_orders


class RankedCourse(unittest.TestCase):
    def test_recalculate_reciprocal_order_and_subset(self):
        lex=list(range(40))
        dense=list(reversed(lex))
        rec=dict(A=lex,B=dense[-12:],C=dense,D=dense,E=combine_orders(lex,dense))
        check.validate(rec,40)
        for name in "BE":
            bad=dict(rec)
            bad[name]=rec[name][::-1]
            with self.assertRaises(ValueError):
                check.validate(bad,40)

    def test_independent_round_robin(self):
        rng=random.Random(239)
        for n in (15,16,40,90):
            for order in ([list(range(n))]*5,[rng.sample(range(n),n) for _ in range(5)]):
                answer=check.diverse(order)
                self.assertEqual(answer,allocate(order))
                self.assertEqual(len({i for row in answer for i in row}),15)
        with self.assertRaises(ValueError):
            check.diverse([[0,1,2]]*5)

    def test_coverage_when_published(self):
        if not (check.HERE/"course.json").exists():
            self.skipTest("Awaiting frozen transfer rankings")
        self.assertEqual(set(check.verify()),set("ABCDEFG"))
