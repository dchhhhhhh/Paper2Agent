import tempfile
from pathlib import Path
import unittest

import numpy as np
import torch

from paperflow.quality import dkd_flip as f


class TwoViewTests(unittest.TestCase):
    def test_orientation(self):
        x=np.arange(2*3*32*32,dtype=np.uint8).reshape(2,3,32,32)
        y=np.array([2,8])
        cfg=dict(mean=[.485,.45,.408],std=[.226,.227,.28])
        original,_=f.ev.cpu.batch((x,y),slice(None),cfg)
        alternative=f.ev.normalize(x[:,:,:,::-1].copy(),cfg)
        self.assertTrue(torch.equal(original.flip(-1),alternative))
        self.assertFalse(torch.equal(original.flip(-2),alternative))

    def test_frozen_labels_and_fusion(self):
        labels=np.arange(10000,dtype=np.int64)%100
        a=labels.astype(np.uint8)
        b=a.copy()
        a[:8]+=1
        b[5:10]+=1
        measured=f.tally(a,b,labels)
        self.assertEqual(measured["pairs"],dict(both_right=9990,both_wrong=3,gained=5,lost=2,delta_pp=.03))
        self.assertEqual(sum(measured["correct_by_class"]["two_views"]),measured["hits"])
        x=np.eye(100,dtype=np.float32)[:2]
        y=x[::-1]
        self.assertEqual(f.fuse(x,y).dtype,np.float64)
        np.testing.assert_array_equal(f.fuse(x,y).argmax(1),[0,0])
        np.testing.assert_array_equal(f.fuse(x,y*2).argmax(1),[1,0])
        with tempfile.TemporaryDirectory() as d:
            path=Path(d)/"a.npy"
            self.assertEqual(f.store_array(path,x),f.store_array(path,x.copy()))
            with self.assertRaises((ValueError,RuntimeError)):
                f.store_array(path,y)
