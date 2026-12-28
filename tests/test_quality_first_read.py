from copy import deepcopy
from random import Random
from unittest import TestCase
from paperflow.quality import first_read as fr


class FirstRead(TestCase):
    def test_boundaries_and_backfill(self):
        rng = Random(8921)
        for n in [1,2,8,14,15,16,17,19,31,68,113]:
            for roles in (["other"]*n, ["method"]*(n-1)+["experiment"],
                          ["experiment"]*(n-1)+["method"],
                          [rng.choice(("method","other","experiment")) for _ in range(n)]):
                sizes = [rng.randint(1,500) for _ in roles]
                result = fr.select(roles,sizes,[rng.random() for _ in roles],[-i for i in range(n)])
                self.assertEqual(tuple(result),fr.ARMS)
                lengths = {k:sum(sizes[i] for i in row) for k,row in result.items()}
                self.assertLessEqual(lengths["C"], lengths["U"])
                for key,row in result.items():
                    self.assertEqual(len(row), len(set(row)))
                    self.assertTrue(all(0 <= i < n for i in row))
                    if key!="C" or n<=15:
                        self.assertEqual(len(row), min(n,15))
                flat = fr.select(roles,sizes,[0.]*n,[0.]*n)
                self.assertEqual(set(flat["J"]),set(flat["B"]))

    def test_document_only_and_no_mutation(self):
        texts = ["We define y = x. (2)", "Implementation uses two devices."]*10
        roles = ["method","experiment"]*10
        before = deepcopy([texts,roles])
        weights = [0.]*len(fr.NAMES)
        weights[fr.NAMES.index("equation")]=1.
        old = fr.shortlist(texts, roles, weights)
        self.assertEqual(old["R"][:10], list(range(0,20,2)))
        self.assertEqual([texts,roles],before)
        self.assertEqual(old,fr.shortlist(texts, roles, weights))
        for bad in ([float("nan")]*len(weights),[],[1e5]*len(weights)):
            with self.assertRaises(ValueError):
                fr.shortlist(texts,roles,bad)

    def test_no_duplicated_centers_for_small_subsections(self):
        # Short experimental sections can create backfill positions inside method intervals.
        for m in range(1,35):
            for e in range(1,27):
                roles = ["method"]*m+["experiment"]*e+["other"]*3
                for shuffled in (roles, sorted(roles, reverse=True)):
                    n = len(shuffled)
                    fr.select(shuffled,[1]*n,list(range(n)),list(range(n,0,-1)))
