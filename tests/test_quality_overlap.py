from itertools import combinations
from unittest import TestCase

import numpy as np

from evidence.accuracy import pairs
from evidence.accuracy.dkd import overlap


class CrossViews(TestCase):
    def test_four_predictions_keep_all_direct_pair_counts(self):
        labels=np.arange(10000)%100
        rng=np.random.default_rng(915310)
        y=[(labels+(rng.random(10000)<q).astype(int))%100 for q in (.2,.35,.4,.25)]
        table=overlap.counts(labels,y)
        for i,j in combinations(range(4),2):
            self.assertEqual(overlap.project(table,i,j),pairs.matched(y[i],y[j],labels))
        a,l,f,w=[z==labels for z in y]
        values=overlap.describe(table)
        self.assertEqual(values["recovered"]["both"],int((~a&l&f).sum()))
        self.assertEqual(values["damaged"]["head"],int((a&~l&f).sum()))
        self.assertEqual(values["only_joint_correct"],int((~a&~l&~f&w).sum()))
        self.assertEqual(values["only_joint_wrong"],int((a&l&f&~w).sum()))
        self.assertEqual(sum(values["recovered"].values()),int((~a).sum()))
        self.assertEqual(sum(values["damaged"].values()),int(a.sum()))
        table[8][1]+=1
        with self.assertRaises(ValueError):
            overlap.describe(table)
