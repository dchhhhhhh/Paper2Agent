from unittest import TestCase
import numpy as np

from evidence.accuracy.dkd import teacher_score as report


class TeacherEvidence(TestCase):
    def test_tied_scores_use_lowest_class_id(self):
        values = np.zeros((3,100), dtype=np.float32)
        labels = np.array([0,3,99])
        ranks = report.top(values)
        self.assertEqual(ranks.tolist(), [list(range(5))]*3)
        self.assertEqual(report.bins(ranks, labels).tolist(), [0,1,2])
        values[0,0] = float("nan")
        with self.assertRaises(ValueError):
            report.top(values)

    def test_joint_errors_are_distinct_from_single_errors(self):
        patterns = [[30, 0, 10] + [0]*12 + [60] for _ in range(100)]
        cells = [[c,mask,a,t,e,n] for c in range(100) for mask,a,t,e,n in (
            (0,1,0,0,10), (0,2,2,1,20), (2,1,0,0,10), (15,0,0,1,60))]
        out = report.project(cells,patterns,8000)
        self.assertEqual(out["miss_A"]["n"], 4000)
        self.assertEqual(out["miss_four"]["n"], 3000)
        self.assertEqual(out["miss_four"]["teacher"], [1000,0,2000])
        self.assertEqual(out["miss_four"]["same_wrong"], 2000)
        with self.assertRaises(ValueError):
            report.project(cells,patterns,7999)
        with self.assertRaises(ValueError):
            report.project(cells+[cells[0]],patterns,8000)
        cells[0][4] = 1
        with self.assertRaises(ValueError):
            report.project(cells,patterns,8000)
