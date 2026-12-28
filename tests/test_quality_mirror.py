"""Check the placement of augmentation, holdout rows, and four-way paired analysis."""
import unittest
from unittest.mock import patch

import numpy as np
import torch

from evidence.accuracy.dkd import mirror_run as run, mirror_score as audit
from evidence.accuracy import pairs


class MirrorStudy(unittest.TestCase):
    def test_only_width_is_reversed(self):
        images = np.arange(4*3*2*5, dtype=np.uint8).reshape(4,3,2,5)
        ids = np.array([3,1])
        result = run.reflect(images,ids)
        np.testing.assert_array_equal(result[:,:,:,0],images[ids,:,:,-1])
        np.testing.assert_array_equal(result[:,:,:,3],images[ids,:,:,1])
        self.assertFalse(np.shares_memory(images,result))
        for bad in ([1,1], [-1,2], [4], []):
            with self.assertRaises(ValueError):
                run.reflect(images,np.array(bad))

    def test_mirror_rows_pair_with_their_source_labels(self):
        a,b = np.array([4,0,2],dtype=np.int64), np.array([5,1,3],dtype=np.int64)
        labels = np.arange(6,dtype=np.int64)
        views = {"features":torch.arange(6), "scores":torch.arange(6)*2}
        flipped = {k:x[a]+10 for k,x in views.items()}
        with patch.object(run.adjust,"choose") as capture:
            run.mirrored_head(views,flipped,labels,None,a,b)
            data,y,_,fit,select = capture.call_args.args
            np.testing.assert_array_equal(y[fit],np.r_[a,a])
            np.testing.assert_array_equal(data["features"][fit],np.r_[a,a+10])
            np.testing.assert_array_equal(data["features"][select],b)
            np.testing.assert_array_equal(y[select],b)
        with self.assertRaises(ValueError):
            run.mirrored_head(views,flipped,labels,None,a,a)

    def test_one_direction_is_chosen_with_the_same_original_holdout(self):
        rng = torch.Generator().manual_seed(35)
        x = torch.randn(42,5,generator=rng)
        head = torch.randn(6,3,generator=rng)
        def sample(z):
            return dict(features=z, scores=z@head[:-1]+head[-1])
        labels = np.tile(np.arange(3,dtype=np.int64),14)
        a,b = np.arange(30,dtype=np.int64), np.arange(30,42,dtype=np.int64)
        _,report = run.mirrored_head(sample(x),sample(x[a].flip(1)),labels,head,a,b)
        _,old = run.adjust.choose(sample(x),labels,head,a,b)
        self.assertEqual(report["fit_rows"],60)
        self.assertEqual(report["trials"][0],old["trials"][0])
        self.assertEqual(report["selected"]["n"],12)

    def test_marginals_and_interaction_follow_one_label_order(self):
        labels = np.repeat(np.arange(100),100)
        correct = [61,67,65,69]
        rows,items = [],[]
        for i,count in enumerate(correct):
            x = (labels+(np.arange(10000)%100>=count))%100
            rows.append(x)
            items.append((("original","two_views")[i%2],dict(hits=count*100),x,[count]*100))
        data = audit.horizon.joint(rows,labels)
        with patch.object(pairs,"N",64):
            result = audit.combine(data,items)
            self.assertEqual(result["effects"]["training"]["pairs"]["delta_pp"],4)
            self.assertEqual(result["effects"]["one_vs_two"]["pairs"]["delta_pp"],-2)
            self.assertEqual(result["interaction"]["delta_pp"],-2)
            with self.assertRaises(ValueError):
                audit.combine(data,items[::-1])
            data[7][0] += 1
            with self.assertRaises(ValueError):
                audit.combine(data,items)

    def test_cannot_score_just_one_selected_student(self):
        with self.assertRaises(ValueError):
            run.execute(None,None,"score","24")
