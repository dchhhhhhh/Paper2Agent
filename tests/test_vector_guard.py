from unittest import TestCase
from paperflow.quality import vector_guard as guard


def measured(large, small, stable=True):
    return dict(stable=stable, sizes=[dict(h=h, scale=1., jump=j)
                                     for h,j in zip((1.2e-4,3.e-5), (large,small))])


class VectorCheck(TestCase):
    def test_a_small_constant_gap_is_different_from_smooth_curvature(self):
        self.assertFalse(guard.contracts(measured(.001,.001)))
        self.assertTrue(guard.contracts(measured(.001,.00025)))
        self.assertFalse(guard.contracts(measured(.001,.00025,False)))
        self.assertTrue(guard.contracts(measured(1.e-15,1.e-15)))

    def test_never_probe_without_a_single_lead(self):
        def unexpected(seed):
            self.fail("No follow-up should run")
        for coords in (None, [[0,1],[0,2]]):
            record=dict(training_authorized=False, decisions=dict(
                D=dict(status="failed" if coords else "quiet",coordinates=coords)))
            hint=dict(coordinate=None, training_authorized=False)
            self.assertIsNone(guard.inspect(record, hint, unexpected))
            hint["training_authorized"]=True
            with self.assertRaises(ValueError):
                guard.inspect(record, hint, unexpected)
