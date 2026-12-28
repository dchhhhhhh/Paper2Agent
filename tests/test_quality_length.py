"""Cross-check the longer schedule from every update, including resume boundaries."""
import copy
import struct
import unittest

from evidence.accuracy.dkd import length_run as run, length_audit as audit
from paperflow.quality import budget_run as old


class DecayLength(unittest.TestCase):
    def test_new_decay_and_original_last_four(self):
        for k in range(12*782):
            self.assertEqual(run.rate("short",k),.05 if k<8*782 else old.rate("linear",k-8*782))
        self.assertEqual(run.rate("short",0),run.rate("long",0))
        self.assertLess(run.rate("long",1),run.rate("short",1))
        self.assertAlmostEqual(run.rate("long",12*782-1)*3,run.rate("short",12*782-1))
        for k in (12*782,-1,False):
            with self.assertRaises(ValueError):
                run.rate("long",k)

    def test_every_learning_rate_is_covered_in_epoch_order(self):
        for arm in audit.DECAY:
            for e in range(49,61):
                values=[run.rate(arm,(e-49)*782+k) for k in range(782)]
                prefix=""
                for v in values:
                    prefix=old.chain(prefix,struct.pack("<d",v))
                self.assertEqual((values[0],values[-1],prefix),audit.schedule(arm,e))

    def test_same_ancestor_and_required_shared_inputs(self):
        a,b=[audit.signature(audit.HERE,k) for k in audit.DECAY]
        for tag in ("arm","decay_epochs"):
            self.assertNotEqual(a.pop(tag),b.pop(tag))
        self.assertEqual(a,b)
        rows=[dict(order=i,inputs=i) for i in range(12)]
        short=dict(rng="r",first="f",raw_snapshot={"parameters":"A"},epochs=rows)
        long=copy.deepcopy(short)
        long["raw_snapshot"]["parameters"]="B"
        audit.contrast(short,long)
        long["epochs"][7]["inputs"]="changed"
        with self.assertRaises(ValueError):
            audit.contrast(short,long)
