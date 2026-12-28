"""A heading may move a passage, but cannot remove one or alter a within-role tie."""
from copy import deepcopy
import random
from unittest import TestCase

from paperflow.quality import section_bias as soft, sections
from evidence.accuracy.retrieval import bias_check, bias_run


class RolePrior(TestCase):
    def test_partial_sort_matches_whole_corpus_with_ties(self):
        rng = random.Random(1911)
        for n in (1, 7, 15, 50, 109):
            roles = rng.choices(soft.ROLES, k=n)
            scores = [rng.randrange(-3, 5)*.5 for _ in range(n)]
            order = list(range(n))
            rng.shuffle(order)
            order.sort(key=lambda j: -scores[j])
            for k in (3, 15):
                items = soft.candidates(roles, scores, order, k)
                for topic in soft.ROLES:
                    b = [.5, -.5, .2]
                    fit = {"global": {"bias": b}, "groups": [{"bias": [-v for v in b]}]*3}
                    result = soft.rankings(items, topic, fit, k)
                    self.assertEqual(result["D"], order[:k])
                    self.assertEqual(result["H"], sections.promote(order, roles, topic)[:k])
                    for name, sign in (("G", 1), ("E", -1)):
                        expected = sorted(order, key=lambda i: -(scores[i]+sign*b[soft.ROLES.index(roles[i])]))
                        self.assertEqual(result[name], expected[:k])

    def test_change_only_when_relevant(self):
        rows = [soft.mass("other", soft.ROLES, [1000., 1000., 1000.], [1, 2])]*20
        doc = bias_run.solve(rows)
        bias_check.stationary(rows, doc)
        self.assertLess(doc["bias"][0], 0)
        self.assertAlmostEqual(doc["bias"][1], doc["bias"][2])
        self.assertLess(doc["change"], 0)
        other = deepcopy(doc)
        other["bias"][1] *= -1
        with self.assertRaises(ValueError):
            bias_check.stationary(rows, other)

    def test_unknown_sections_preserve_every_rank(self):
        order = [1, 3, 0, 2]
        kept = soft.candidates(["other"]*4, [2., 3., 2., 3.], order)
        self.assertEqual(soft.apply(kept, [1., -1., -.4], "method"), order[:3])
        with self.assertRaises(ValueError):
            soft.mass("other", soft.ROLES, [1, 2, 3], [])
